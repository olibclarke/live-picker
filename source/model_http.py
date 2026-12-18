# SPDX-License-Identifier: AGPL-3.0-only
"""Same-origin transfer of saved model weights in either picker server."""
import json
import re
from urllib.parse import parse_qs

from model_library import MAX_MODEL_BYTES


IMPORT = '/api/models/import'
EXPORT = '/api/models/export'


def _request(upload, query, body):
    fields = {'mode', 'sample', 'version'}
    if upload:
        values = parse_qs(query, keep_blank_values=True, strict_parsing=True,
                          max_num_fields=3, errors='strict')
        if set(values) != fields or not re.fullmatch('[0-9]{1,16}', values['version'][0]):
            raise ValueError
        data = {k: v[0] for k,v in values.items()}
        data['version'] = int(data['version'])
    else:
        data = json.loads(body)
        if (query or not isinstance(data, dict) or set(data) != fields | {'model_id'}
                or not isinstance(data['model_id'], str)
                or not re.fullmatch('[0-9a-f]{64}', data['model_id'])):
            raise ValueError
    if (data['mode'] not in ('particle','filament') or type(data['version']) is not int
            or not isinstance(data['sample'], str)):
        raise ValueError
    return data


def _transfer(server, data, upload):
    """Resolve inside the session worker after reading the upload. Never open a different sample."""
    mode = data['mode']
    hub = getattr(server, 'hub', None)
    if hub is not None and (hub.busy or hub.training()):
        raise ValueError('Wait for the current operation to finish.')
    if mode == 'particle':
        room = getattr(server, 'teaching', None)
        session = getattr(room, 'current', None)
        if (session is None or data['sample'] != session.source.name
                or (hub is not None and (hub.sample is None or room.owner is not hub.sample or hub.filaments))):
            raise ValueError('Open the current particle sample and try again.')
    else:
        session = (hub and hub.filaments) or getattr(server, 'filaments', None)
        if (session is None or data['sample'] != (session.config.get('sample') or '')
                or 'yolo' not in session.fit_methods):
            raise ValueError('Open the current filament sample and try again.')
    session.check(data)
    if upload is not None:
        return session.library.import_model(mode, upload)
    return session.library.export_model(mode, data['model_id'])


def post_model(handler):
    """Accept a bounded, unencoded binary upload or a short JSON download request."""
    path, _, query = handler.path.partition('?')
    upload = path == IMPORT
    headers = handler.headers
    if (not handler.valid_origin() or len(headers.get_all('Host', [])) != 1
            or headers.get_all('Origin') != ['http://' + headers['Host']]):
        return handler.send(dict(error='Open the picker on its own origin.'), status=403)
    mime = 'application/octet-stream' if upload else 'application/json'
    if (len(headers.get_all('Content-Type', [])) != 1 or headers.get_content_type() != mime
            or 'Content-Encoding' in headers or 'Transfer-Encoding' in headers):
        return handler.send(dict(error='Unsupported model request format.'), status=415)
    if (len(headers.get_all('Content-Length', [])) != 1
            or not re.fullmatch('[1-9][0-9]{0,9}', headers['Content-Length'])):
        return handler.send(dict(error='Invalid model request size.'), status=400)
    length = int(headers['Content-Length'])
    if length > (MAX_MODEL_BYTES if upload else 8192):
        return handler.send(dict(error='The model request is too large.'), status=413)
    body = handler.rfile.read(length)
    try:
        if len(body) != length:
            raise ValueError
        data = _request(upload, query, body)
    except (ValueError, RecursionError):
        return handler.send(dict(error='Invalid model request.'), status=400)
    try:
        result = handler.server.pool.submit(_transfer, handler.server, data, body if upload else None).result()
    except ValueError as exc:
        return handler.send(dict(error=str(exc)), status=400)
    except (RuntimeError, OSError, OverflowError, ImportError):
        return handler.send(dict(error='Could not transfer this model. Check the picker installation and storage.'), status=500)
    if upload:
        return handler.send(result)
    filename = f"live-picker-{data['mode']}-{data['model_id'][:12]}.safetensors"
    handler.send_response(200)
    handler.send_header('Content-Type', 'application/octet-stream')
    handler.send_header('Content-Disposition', f'attachment; filename="{filename}"')
    handler.send_header('Content-Length', str(len(result)))
    handler.send_header('Cache-Control', 'no-store')
    handler.end_headers()
    try:
        handler.wfile.write(result)
    except (ConnectionResetError, BrokenPipeError):
        pass
