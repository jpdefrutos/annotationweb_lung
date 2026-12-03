"""
Export several tasks at once.

Each task is exported with the normal exporter for its type into its own folder,
<path>/<task name>/, using the exporter's form filled in with defaults: every
subject/dataset the form offers, no deleting, and no copying of frame images where
the exporter makes that optional. Exporters whose forms need real choices are
skipped rather than guessed (see default_form_data). For types with several
exporters the caller picks one; otherwise the "Default ..." one is used. A summary.csv in <path> lists
how each task went. Used by the "Export selected" page and the export_tasks
management command.
"""
import csv
import os
import re
import time
from collections import Counter

from django import forms

from common.exporter import find_all_exporters

# Fields the batch export always sets itself, whatever their initial value is.
FORCED_VALUES = {
    'delete_existing_data': False,
    'copy_images': False,
}


SUMMARY_FILE = 'summary.csv'
SUMMARY_FIELDS = ['task_id', 'task_name', 'task_type', 'folder', 'status', 'exporter', 'message', 'seconds']


class CannotFillForm(Exception):
    """The exporter's form has options that need a person to choose them."""


class NothingToExport(CannotFillForm):
    """The task has no subjects/datasets to export."""


def exporter_name(exporter_class):
    return getattr(exporter_class, 'name', exporter_class.__name__)


def exporters_for(task_type):
    """The exporters for a task type in a fixed order: "Default ..." first, then by name.
    (find_all_exporters returns them in file-system order.)"""
    return sorted(find_all_exporters(task_type),
                  key=lambda c: (not exporter_name(c).lower().startswith('default'), exporter_name(c).lower()))


def find_exporter(task_type, text, exporters=None):
    """The exporter for task_type whose name is `text`, or contains it (case insensitive) as the only one.
    Raises ValueError if there is no such exporter, or several."""
    exporters = exporters_for(task_type) if exporters is None else exporters
    exact = [c for c in exporters if exporter_name(c).lower() == text.lower()]
    found = exact or [c for c in exporters if text.lower() in exporter_name(c).lower()]
    if len(found) != 1:
        names = ', '.join('"%s"' % exporter_name(c) for c in exporters) or 'none'
        raise ValueError('%s exporter matching "%s" for %s; the exporters are: %s' % (
            'No' if not found else 'More than one', text, task_type, names))
    return found[0]


def clean_name(name):
    """The task name made safe as a folder name."""
    return re.sub(r'[^\w.,\- ]+', '_', name).strip(' .') or 'task'


def names_needing_id():
    """Cleaned task names (lower case) whose folders get the task id appended: names that more
    than one task in the database has, and names that equal such a task's "<name>_<id>" folder.
    Based on all tasks, so a task's folder does not depend on which tasks are exported together."""
    from annotationweb.models import Task
    tasks = [(task_id, clean_name(name).lower()) for task_id, name in Task.objects.values_list('id', 'name')]
    counts = Counter(name for _, name in tasks)
    shared = {name for name, count in counts.items() if count > 1}
    return shared | {'%s_%d' % (name, task_id) for task_id, name in tasks if name in shared}


def folder_name(task, used, shared=frozenset()):
    """A file-system safe folder name for the task, unique among `used`.

    A task whose name is in `shared` (see names_needing_id) always gets its id appended, so its
    folder is the same whichever tasks are exported together and same-named tasks never share one."""
    base = clean_name(task.name)
    suffix = '_%d' % task.id
    name = base + suffix if base.lower() in shared else base
    while name.lower() in used:
        name = base + suffix
        suffix += '_'  # only if a task is literally named "<name>_<id>"
    used.add(name.lower())
    return name


def default_form_data(form, path):
    """Data for the exporter's form: the path, every subject/dataset of its one subject/dataset list,
    and the default of each on/off option and choice.

    Raises CannotFillForm when guessing would give wrong output: several subject/dataset lists (e.g.
    training and validation) or options without an obvious default (sizes, label lists, ...)."""
    data = {}
    lists = []
    unknown = []
    empty = []
    for name, field in form.fields.items():
        if name == 'path':
            data[name] = path
        elif name in FORCED_VALUES:
            if FORCED_VALUES[name]:
                data[name] = 'on'
        elif isinstance(field, forms.ModelMultipleChoiceField):
            lists.append(name)
            data[name] = list(dict.fromkeys(str(pk) for pk in field.queryset.values_list('pk', flat=True)))
            if not data[name]:
                empty.append(name)
        elif isinstance(field, forms.BooleanField):
            if field.initial:
                data[name] = 'on'
            elif field.required:  # would have to be ticked by a person
                unknown.append(name)
        elif (isinstance(field, forms.ChoiceField) and not isinstance(field, (forms.MultipleChoiceField, forms.ModelChoiceField))
              and field.initial not in (None, '')):
            data[name] = str(field.initial)
        else:
            unknown.append(name)
    problems = []
    if len(lists) > 1:
        problems.append('several subject/dataset lists (%s)' % ', '.join(lists))
    if unknown:
        problems.append('options that must be chosen (%s)' % ', '.join(unknown))
    if problems:
        raise CannotFillForm('The exporter has %s; export this task on its own' % ' and '.join(problems))
    if empty:
        raise NothingToExport('Nothing to export: the task has no %s' % ', '.join(empty))
    return data


def export_task(task, path, exporter_class):
    """Export one task into `path`. Returns (status, exporter name, message)."""
    if exporter_class is None:
        return 'skipped', '', 'No exporter for task type ' + task.type
    exporter = exporter_class()
    exporter.task = task
    name = exporter_name(exporter_class)
    try:
        data = default_form_data(exporter.get_form(), path)
    except CannotFillForm as e:
        return 'skipped', name, str(e)
    except Exception as e:
        return 'failed', name, '%s: %s' % (type(e).__name__, e)
    try:
        os.makedirs(path, exist_ok=True)
        form = exporter.get_form(data=data)
        if not form.is_valid():
            errors = '; '.join('%s: %s' % (field, ' '.join(errs)) for field, errs in form.errors.items())
            return 'failed', name, 'Export options not accepted: ' + errors
        success, message = exporter.export(form)
    except Exception as e:
        return 'failed', name, '%s: %s' % (type(e).__name__, e)
    return ('ok' if success else 'failed'), name, str(message)


def export_tasks(tasks, path, exporter_choices=None, exporters_by_type=None):
    """Export each task into <path>/<task folder>/ and write <path>/summary.csv.

    exporter_choices: {task type: exporter name} for types with several exporters; other types
    use the first of exporters_for(). exporters_by_type: {task type: exporters_for(type)} already
    looked up (loading the exporters is slow). One failing task does not stop the others.
    Returns the list of result dicts. Raises ValueError for an unknown exporter name, and OSError
    if `path` or the summary cannot be created; both before any task is exported.
    """
    exporter_choices = exporter_choices or {}
    exporters_by_type = exporters_by_type or {}
    chosen = {}
    for task in tasks:
        if task.type not in chosen:
            exporters = exporters_by_type.get(task.type)
            if exporters is None:
                exporters = exporters_for(task.type)
            if task.type in exporter_choices:
                chosen[task.type] = find_exporter(task.type, exporter_choices[task.type], exporters)
            else:
                chosen[task.type] = exporters[0] if exporters else None
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(path, exist_ok=True)
    used = {SUMMARY_FILE}  # no task folder may take the summary's name
    shared = names_needing_id()
    results = []
    # Written row by row, so a run that is cut off (e.g. by a request timeout) still shows what was done.
    with open(os.path.join(path, SUMMARY_FILE), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        f.flush()
        for task in tasks:
            folder = folder_name(task, used, shared)
            start = time.time()
            status, exporter, message = export_task(task, os.path.join(path, folder), chosen[task.type])
            result = {
                'task_id': task.id,
                'task_name': task.name,
                'task_type': task.type,
                'folder': folder,
                'status': status,
                'exporter': exporter,
                'message': message,
                'seconds': round(time.time() - start, 1),
            }
            results.append(result)
            writer.writerow(result)
            f.flush()
    return results
