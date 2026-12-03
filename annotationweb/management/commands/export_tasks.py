from django.core.management.base import BaseCommand, CommandError

from annotationweb.models import Task
from common import batch_export


class Command(BaseCommand):
    help = ('Export several tasks at once, each with the default exporter for its type, into '
            '<path>/<task name>/, plus <path>/summary.csv. Frame images are not copied. '
            'Example: manage.py export_tasks /data/export --type bronchoscopy_bounding_box --type subsequence_classification')

    def add_arguments(self, parser):
        parser.add_argument('path', help='Folder to export to (created if missing)')
        parser.add_argument('--task', type=int, action='append', default=[], metavar='ID',
                            help='Task id (can be repeated)')
        parser.add_argument('--type', action='append', default=[], choices=[t for t, _ in Task.TASK_TYPES],
                            help='Task type (can be repeated)')
        parser.add_argument('--name', action='append', default=[], metavar='TEXT',
                            help='Only tasks whose name contains TEXT, case insensitive (can be repeated: any of them)')
        parser.add_argument('--all', action='store_true', help='Export every task (needed when no filter is given)')
        parser.add_argument('--exporter', action='append', default=[], metavar='TYPE=NAME',
                            help='Exporter for a task type that has several, by (part of) its name, '
                                 'e.g. cardiac_plax_segmentation=point (can be repeated). '
                                 'Otherwise the "Default ..." exporter is used.')

    def handle(self, *args, **options):
        if not (options['task'] or options['type'] or options['name'] or options['all']):
            raise CommandError('Give --task, --type and/or --name, or --all to export every task')
        tasks = Task.objects.all()
        if options['task']:
            tasks = tasks.filter(pk__in=options['task'])
        if options['type']:
            tasks = tasks.filter(type__in=options['type'])
        if options['name']:
            ids = set()
            for text in options['name']:
                ids.update(tasks.filter(name__icontains=text).values_list('pk', flat=True))
            tasks = tasks.filter(pk__in=ids)
        tasks = list(tasks.order_by('name', 'id'))
        if not tasks:
            raise CommandError('No tasks match')

        # Loading the exporters re-imports every exporter module, so do it once per type.
        exporters_by_type = {task_type: batch_export.exporters_for(task_type)
                             for task_type in dict.fromkeys(task.type for task in tasks)}
        exporter_choices = {}
        for item in options['exporter']:
            task_type, sep, name = item.partition('=')
            if not sep or not name:
                raise CommandError('--exporter must be TYPE=NAME, got "%s"' % item)
            try:
                exporters = exporters_by_type.get(task_type)
                if exporters is None:
                    raise ValueError('None of the selected tasks has type "%s"' % task_type)
                exporter_choices[task_type] = batch_export.exporter_name(
                    batch_export.find_exporter(task_type, name, exporters))
            except ValueError as e:
                raise CommandError(str(e))

        try:
            results = batch_export.export_tasks(tasks, options['path'], exporter_choices, exporters_by_type)
        except ValueError as e:
            raise CommandError(str(e))
        except OSError as e:
            raise CommandError('Could not create the folder or its summary.csv: %s' % e)

        for r in results:
            line = '%-8s %s (%s) -> %s' % (r['status'], r['task_name'], r['task_type'], r['folder'])
            if r['status'] == 'ok':
                self.stdout.write(line)
            else:
                self.stdout.write(self.style.ERROR(line + ': ' + r['message']))
        failed = sum(r['status'] != 'ok' for r in results)
        summary = '%d of %d tasks exported; see summary.csv' % (len(results) - failed, len(results))
        if failed:
            raise CommandError(summary)  # non-zero exit status, for scripts
        self.stdout.write(self.style.SUCCESS(summary))
