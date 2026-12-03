import dataclasses
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import time
from django.conf import settings
from django.contrib.staticfiles import finders
from django.db import transaction
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.http import require_POST
from annotationweb.models import Task, ImageSequence
from common.task import setup_task_context, save_annotation, NoMoreImages
from common.label import get_or_create_task_label
from .models import BronchoscopyBoundingBox
from . import lumen
from common import metaimage

logger = logging.getLogger(__name__)
from subsequence_classification.models import SubsequenceLabel


def _hex_to_rgb(hex_color):
    h = hex_color.lstrip('#')
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _static_version(files):
    """
    Last-modified time of the given static files, appended to their URLs as
    ?v=..., so browsers fetch a new copy after every change instead of running
    a cached old version next to a new template.
    """
    times = []
    for f in files:
        path = finders.find(f)
        if path:
            times.append(int(os.path.getmtime(path)))
    return max(times) if times else ''


def process_next_image(request, task_id):
    return process_image(request, task_id, None)


def process_image(request, task_id, image_id):
    try:
        context = setup_task_context(request, task_id, Task.BRONCHOSCOPY_BOUNDING_BOX, image_id)
        context['javascript_files'] = ['bronchoscopy_boundingbox/bronchoscopy_boundingbox.js',
                                       'bronchoscopy_boundingbox/proposals.js']
        context['static_version'] = _static_version(context['javascript_files'] +
                                                    ['annotationweb/annotationweb.js'])
        context['boxes'] = BronchoscopyBoundingBox.objects.filter(image__in=context['frames'])

        frame_labels = {}
        if context.get('image_sequence'):
            for sl in SubsequenceLabel.objects.filter(
                image__image_annotation__image=context['image_sequence']
            ).select_related('image', 'label'):
                frame_labels[sl.image.frame_nr] = sl.label.name
        context['frame_labels_json'] = json.dumps(frame_labels)
        context['lumen_chunk_frames'] = _chunk_frames()

        return render(request, 'bronchoscopy_boundingbox/process_image.html', context)
    except NoMoreImages:
        return redirect('index')
    except RuntimeError:
        return redirect(request.META.get('HTTP_REFERER', '/'))


def save_boxes(request):
    try:
        with transaction.atomic():
            annotations = save_annotation(request)
            boxes_data = json.loads(request.POST['boxes'])

            task = Task.objects.get(pk=int(request.POST['task_id']))
            label_colors = {}
            for frame_boxes in boxes_data.values():
                for box in frame_boxes:
                    name = box.get('label', '').strip()
                    if name and name not in label_colors:
                        label_colors[name] = box.get('color', '#e6194b')
            for name, hex_color in label_colors.items():
                get_or_create_task_label(task, name, _hex_to_rgb(hex_color))

            for annotation in annotations:
                frame_nr = str(annotation.frame_nr)
                if frame_nr not in boxes_data:
                    continue  # key frame exists but user drew no boxes on it
                for box in boxes_data[frame_nr]:
                    BronchoscopyBoundingBox.objects.create(
                        image=annotation,
                        x=int(box['x']),
                        y=int(box['y']),
                        width=int(box['width']),
                        height=int(box['height']),
                        label=box.get('label', ''),
                    )
        return JsonResponse({'success': 'true', 'message': 'Completed'})
    except Exception as e:
        return JsonResponse({'success': 'false', 'message': str(e)})


# Max frames per suggestion request; reading the .mhd frames dominates the
# time (~0.1 s per 1920x1080 frame), so this keeps a request well under a minute.
MAX_PROPOSAL_FRAMES = 300

# Frames per request the page asks for (settings.LUMEN_CHUNK_FRAMES). A request
# blocks a server worker while it computes: 25 frames of 1920x1080 take about
# 3-4 s, well under the usual 30 s worker/proxy timeouts (Gunicorn's default).
DEFAULT_CHUNK_FRAMES = 25


def _chunk_frames():
    try:
        n = int(getattr(settings, 'LUMEN_CHUNK_FRAMES', DEFAULT_CHUNK_FRAMES))
    except (TypeError, ValueError):
        n = DEFAULT_CHUNK_FRAMES
    return max(1, min(n, MAX_PROPOSAL_FRAMES))


# A page sends a load token "<page id>-<load nr>" with each request, the load
# number counting up with each Reload suggestions. Each request leaves an empty
# marker file loads/<page id>/<load nr>, and a request stops computing (between
# frames) once a marker with a higher number exists for its page: its result
# would be thrown away. Only higher numbers count, so a request of an older
# load that arrives late can never stop a newer one, and no locking is needed.
LOAD_TOKEN_RE = re.compile(r'^([0-9a-f]{8,32})-([0-9]{1,9})$')
LOAD_MARKER_MAX_AGE = 24 * 3600


def _load_dir(page_id):
    return os.path.join(_lumen_cache_dir(), 'loads', page_id)


def _start_load(page_id, nr):
    """Leaves the marker of load nr of the page. False if it could not be written."""
    folder = _load_dir(page_id)
    try:
        os.makedirs(folder, exist_ok=True)
        open(os.path.join(folder, str(nr)), 'a').close()
        names = os.listdir(folder)
    except OSError:
        logger.warning('Could not write the load marker in %s', folder, exc_info=True)
        return False
    for name in names:          # older loads' markers are not needed any more
        if name.isdigit() and int(name) < nr:
            try:
                os.remove(os.path.join(folder, name))
            except OSError:
                pass
    return True


def _newer_load_started(page_id, nr):
    try:
        names = os.listdir(_load_dir(page_id))
    except OSError:
        return False                # folder gone (e.g. pruned): keep computing
    return any(name.isdigit() and int(name) > nr for name in names)


def _lumen_cache_dir():
    return getattr(settings, 'LUMEN_CACHE_DIR',
                   os.path.join(settings.BASE_DIR, 'lumen_cache'))


_lumen_code_hash = None


def _lumen_code_version():
    """
    Hash of the code the results come from (lumen.py and the frame reader
    common/metaimage.py), so cached suggestions are recomputed after a change.
    """
    global _lumen_code_hash
    if _lumen_code_hash is None:
        h = hashlib.sha1()
        for module in (lumen, metaimage):
            with open(module.__file__.replace('.pyc', '.py'), 'rb') as f:
                h.update(f.read())
        _lumen_code_hash = h.hexdigest()[:12]
    return _lumen_code_hash


def _proposal_cache_path(sequence, frames, params, start, end, state):
    """
    The browser loads the suggestions for the whole video in chunks every time
    the page opens, so each chunk's response is kept on disk. The key covers
    everything the result depends on: the video's files, the lumen code, the
    params, the frames and the tracker state the chunk continues from (which,
    for chunks after the first, is the state from the previous cached chunk).
    """
    # The file times and sizes of every frame the result depends on, so
    # replaced frames are computed again: the chunk, the frames read past it
    # (short-track filtering) and the samples the scope area comes from.
    ahead = end + lumen.lookahead_frames(params)
    files = lumen.files_signature([frames[f] for f in range(start, ahead + 1) if f in frames] +
                                  lumen.scope_sample_paths(frames))
    key = json.dumps({'code': _lumen_code_version(), 'params': dataclasses.asdict(params),
                      'start': start, 'end': end, 'state': state, 'files': files,
                      'nr_frames': len(frames)}, sort_keys=True)
    name = hashlib.sha1(key.encode('utf-8')).hexdigest()
    return os.path.join(_lumen_cache_dir(), lumen.cache_key_for(sequence) + '_rows', name + '.json')


# Stored suggestions not used for this long are deleted (every settings change
# or forced reload writes a new set, which is otherwise never read again).
PROPOSAL_CACHE_MAX_AGE = 30 * 24 * 3600
_last_prune = 0.0


def _read_cached(path):
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None                 # missing or damaged: compute again
    if not (isinstance(data, dict) and 'rows' in data):
        return None
    try:
        os.utime(path)              # in use: not pruned
    except OSError:
        pass
    return data


def _prune_cache():
    """Deletes stored suggestions and scope areas unused for PROPOSAL_CACHE_MAX_AGE (at most every 6 h)."""
    global _last_prune
    now = time.time()
    if now - _last_prune < 6 * 3600:
        return
    _last_prune = now
    root = _lumen_cache_dir()
    try:
        entries = os.listdir(root)
    except OSError:
        return
    # chunk files in <video>_rows/, and the scope-area files (a new one is
    # written whenever a video's frames change)
    # (and temporary files a killed process may have left)
    paths = [os.path.join(root, d) for d in entries if d.endswith(('_scope.npz', '.tmp.npz'))]
    try:
        loads = [os.path.join(root, 'loads', n) for n in os.listdir(os.path.join(root, 'loads'))]
    except OSError:
        loads = []
    for path in loads:              # one folder per page; adding a marker updates its time
        try:
            if now - os.stat(path).st_mtime > LOAD_MARKER_MAX_AGE:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
        except OSError:
            pass
    for d in entries:
        if d.endswith('_rows'):
            try:
                paths += [os.path.join(root, d, n) for n in os.listdir(os.path.join(root, d))]
            except OSError:
                pass
    for path in paths:
        try:
            if now - os.stat(path).st_mtime > PROPOSAL_CACHE_MAX_AGE:
                os.remove(path)
        except OSError:
            pass


def _write_cached(path, data):
    tmp = '%s.%s.tmp' % (path, secrets.token_hex(4))
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(tmp, path)       # atomic: no half-written file
    except OSError:
        logger.warning('Could not cache box suggestions in %s', path, exc_info=True)
        try:
            os.remove(tmp)          # e.g. disk full: no half-written leftovers
        except OSError:
            pass
    _prune_cache()


@require_POST
def propose_boxes(request):
    """
    Lumen box proposals for frames [start, start+count) of an image sequence.

    POST: task_id, image_sequence_id, start, count, params (JSON object),
    state (JSON object from the previous response, or empty), optional load
    ("<page id>-<load nr>": a request whose page has started a newer load
    stops and returns 409 with cancelled: true). Returns
    {success, rows, state, frames: [first, last]}. When the params are
    unchanged and start follows the previous chunk, the tracks continue.
    Nothing is saved: proposals only become boxes when the annotator accepts
    them and saves the annotation.
    """
    try:
        task = Task.objects.get(pk=int(request.POST['task_id']),
                                type=Task.BRONCHOSCOPY_BOUNDING_BOX)
        sequence = ImageSequence.objects.select_related('subject').get(
            pk=int(request.POST['image_sequence_id']))
    except (KeyError, ValueError, Task.DoesNotExist, ImageSequence.DoesNotExist):
        return JsonResponse({'success': False, 'message': 'Unknown task or image sequence'}, status=404)
    if not request.user.is_staff and not task.user.filter(pk=request.user.pk).exists():
        return JsonResponse({'success': False, 'message': 'No access to this task'}, status=403)
    if not task.dataset.filter(pk=sequence.subject.dataset_id).exists():
        return JsonResponse({'success': False, 'message': 'Image sequence is not part of this task'}, status=404)

    try:
        start = int(request.POST['start'])
        count = int(request.POST.get('count', 30))
        params = lumen.params_from_dict(json.loads(request.POST.get('params') or '{}'))
        state = json.loads(request.POST.get('state') or 'null')
        load = LOAD_TOKEN_RE.match(request.POST.get('load', ''))
    except (KeyError, ValueError, TypeError, lumen.LumenError) as e:
        return JsonResponse({'success': False, 'message': 'Invalid request: %s' % e}, status=400)
    should_stop = None
    if load and _start_load(load.group(1), int(load.group(2))):
        page_id, nr = load.group(1), int(load.group(2))
        should_stop = lambda: _newer_load_started(page_id, nr)

    try:
        frames = lumen.sequence_frames(sequence)
        if not frames:
            raise lumen.LumenError('This video has no frames')
        first, last = min(frames), max(frames)
        if not first <= start <= last:
            raise lumen.LumenError('Frame %d is outside the video (%d-%d)' % (start, first, last))
        count = max(1, min(count, MAX_PROPOSAL_FRAMES))
        end = min(start + count - 1, last)

        cache_path = _proposal_cache_path(sequence, frames, params, start, end, state)
        # refresh: Reload suggestions with unchanged settings computes again
        cached = None if request.POST.get('refresh') else _read_cached(cache_path)
        if cached is not None:
            return JsonResponse(dict(cached, success=True, cached=True))

        roi, mask = lumen.roi_and_mask(frames, _lumen_cache_dir(),
                                       lumen.cache_key_for(sequence), params.erode)
        runner = lumen.Runner(frames, roi, mask, params, state)
        rows = runner.process(range(start, end + 1), should_stop)
    except lumen.Cancelled:
        return JsonResponse({'success': False, 'cancelled': True,
                             'message': 'Replaced by a newer load'}, status=409)
    except lumen.LumenError as e:
        return JsonResponse({'success': False, 'message': str(e)}, status=400)
    except Exception as e:
        # Anything unexpected still reaches the panel as a readable message
        # instead of a bare HTML 500; the traceback goes to the server log.
        logger.exception('Box suggestions failed for sequence %s', sequence.pk)
        return JsonResponse({'success': False,
                             'message': 'Box suggestions failed: %s: %s' % (type(e).__name__, e)},
                            status=500)

    data = {'rows': rows, 'state': runner.state(), 'frames': [start, end], 'dropped': runner.dropped,
            'skipped': runner.skipped, 'skip_message': runner.skip_message}
    # Kept even with skipped frames: otherwise one permanently bad frame in the
    # first chunk would give a new run (and new keys) on every open, so the
    # whole video would be computed again each time. Reload suggestions with
    # unchanged settings computes again if the frame has been fixed.
    _write_cached(cache_path, data)
    return JsonResponse(dict(data, success=True))
