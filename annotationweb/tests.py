import csv
import os
import shutil
import tempfile
from unittest import mock

from django.contrib.auth.models import User
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase
from django.urls import reverse

from annotationweb.models import Dataset, Subject, ImageSequence, Task, Label, ImageAnnotation, KeyFrameAnnotation
from bronchoscopy_boundingbox.models import BronchoscopyBoundingBox
from common import batch_export
from subsequence_classification.models import SubsequenceLabel


def read_csv(path, delimiter=','):
    with open(path, newline='') as f:
        return list(csv.reader(f, delimiter=delimiter))


class ExportTasksTestCase(TestCase):
    """Two tasks per patient, as on the server: subsequence classification and bronchoscopy boxes."""

    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.out, True)
        self.user = User.objects.create_user('staff', password='x', is_staff=True)
        self.label = Label.objects.create(name='RB1')
        dataset = Dataset.objects.create(name='Bronchoscopy')
        subject = Subject.objects.create(name='P001', dataset=dataset)
        # The images do not exist: copying them would fail the export.
        self.sequence = ImageSequence.objects.create(
            format='/does/not/exist/frame_#.png', subject=subject, nr_of_frames=10)

        self.box_task = self.make_task('P001 boxes', Task.BRONCHOSCOPY_BOUNDING_BOX, dataset)
        frame = self.annotate(self.box_task, 3)
        BronchoscopyBoundingBox.objects.create(image=frame, x=1, y=2, width=30, height=40, label='1,2,a')

        self.subseq_task = self.make_task('P001 subsequence', Task.SUBSEQUENCE_CLASSIFICATION, dataset)
        frame = self.annotate(self.subseq_task, 5)
        SubsequenceLabel.objects.create(image=frame, label=self.label)

    def make_task(self, name, type, dataset):
        task = Task.objects.create(name=name, type=type)
        task.dataset.add(dataset)
        task.label.add(self.label)
        task.user.add(self.user)
        return task

    def annotate(self, task, frame_nr):
        annotation = ImageAnnotation.objects.create(
            image=self.sequence, task=task, user=self.user, comments='', rejected=False)
        return KeyFrameAnnotation.objects.create(frame_nr=frame_nr, image_annotation=annotation)

    def summary(self):
        return {row['task_name']: row for row in csv.DictReader(open(os.path.join(self.out, 'summary.csv')))}


class BatchExportTests(ExportTasksTestCase):

    def test_each_task_in_own_folder_without_images(self):
        results = batch_export.export_tasks([self.box_task, self.subseq_task], self.out)

        self.assertEqual([r['status'] for r in results], ['ok', 'ok'], results)
        rows = read_csv(os.path.join(self.out, 'P001 boxes', 'annotations.csv'))
        self.assertEqual(rows[1][:8], ['P001', '/does/not/exist/frame_#.png', '3', '1,2,a', '1', '2', '30', '40'])
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, 'P001 boxes'))), ['annotations.csv'])
        rows = read_csv(os.path.join(self.out, 'P001 subsequence', 'file_list.csv'), delimiter=';')
        self.assertEqual(rows[1], ['/does/not/exist/frame_5.png', str(self.label.id)])
        summary = self.summary()
        self.assertEqual(summary['P001 boxes']['status'], 'ok')
        self.assertEqual(summary['P001 subsequence']['folder'], 'P001 subsequence')

    def test_task_type_without_exporter_is_skipped(self):
        other = Task.objects.create(name='Video', type=Task.VIDEO_ANNOTATION)
        results = batch_export.export_tasks([other, self.box_task], self.out)
        self.assertEqual([r['status'] for r in results], ['skipped', 'ok'])

    def test_failing_task_does_not_stop_the_others(self):
        class Broken:
            name = 'Broken exporter'

            def get_form(self, data=None):
                raise RuntimeError('boom')

        real = batch_export.find_all_exporters

        def find(task_type):
            return [Broken] if task_type == Task.SUBSEQUENCE_CLASSIFICATION else real(task_type)

        with mock.patch.object(batch_export, 'find_all_exporters', find):
            results = batch_export.export_tasks([self.subseq_task, self.box_task], self.out)
        self.assertEqual([r['status'] for r in results], ['failed', 'ok'])
        self.assertIn('boom', results[0]['message'])
        self.assertEqual(self.summary()['P001 subsequence']['status'], 'failed')

    def test_task_without_subjects_is_skipped(self):
        empty = Task.objects.create(name='Empty', type=Task.BRONCHOSCOPY_BOUNDING_BOX)
        results = batch_export.export_tasks([empty, self.box_task], self.out)
        self.assertEqual([r['status'] for r in results], ['skipped', 'ok'], results)
        self.assertIn('Nothing to export', results[0]['message'])

    def test_task_named_like_the_summary(self):
        self.box_task.name = 'summary.csv'
        self.box_task.save()
        results = batch_export.export_tasks([self.box_task, self.subseq_task], self.out)
        self.assertEqual(results[0]['folder'], 'summary.csv_%d' % self.box_task.id)
        self.assertEqual([r['status'] for r in results], ['ok', 'ok'])
        self.assertEqual(set(self.summary()), {'summary.csv', 'P001 subsequence'})

    def test_folder_names_are_safe_and_unique(self):
        used = set()
        a = Task(id=7, name='P1/../x')
        b = Task(id=8, name='p1_.._x')
        self.assertEqual(batch_export.folder_name(a, used), 'P1_.._x')
        self.assertEqual(batch_export.folder_name(b, used), 'p1_.._x_8')
        self.assertEqual(batch_export.folder_name(Task(id=9, name='..'), used), 'task')
        # A task already named like the suffixed folder.
        used = set()
        names = [batch_export.folder_name(Task(id=i, name=n), used) for i, n in [(1, 'A_7'), (3, 'A'), (7, 'A')]]
        self.assertEqual(names, ['A_7', 'A', 'A_7_'])

    def test_same_named_tasks_keep_their_folders(self):
        dataset = Dataset.objects.get(name='Bronchoscopy')
        copy = self.make_task('P001 boxes', Task.BRONCHOSCOPY_BOUNDING_BOX, dataset)
        # Exported together or alone, each gets the same folder, and neither takes the plain name.
        results = batch_export.export_tasks([self.box_task, copy], self.out)
        self.assertEqual([r['folder'] for r in results],
                         ['P001 boxes_%d' % self.box_task.id, 'P001 boxes_%d' % copy.id])
        results = batch_export.export_tasks([copy], self.out)
        self.assertEqual(results[0]['folder'], 'P001 boxes_%d' % copy.id)
        # A unique name stays without id.
        self.assertEqual(batch_export.export_tasks([self.subseq_task], self.out)[0]['folder'], 'P001 subsequence')

    def test_name_like_another_tasks_folder(self):
        dataset = Dataset.objects.get(name='Bronchoscopy')
        twin = self.make_task('P001 boxes', Task.BRONCHOSCOPY_BOUNDING_BOX, dataset)
        lookalike = self.make_task('P001 boxes_%d' % self.box_task.id, Task.BRONCHOSCOPY_BOUNDING_BOX, dataset)
        together = batch_export.export_tasks([self.box_task, twin, lookalike], self.out)
        alone = batch_export.export_tasks([lookalike], self.out)
        self.assertEqual(alone[0]['folder'], together[2]['folder'])
        self.assertEqual(len({r['folder'] for r in together}), 3)

    def test_required_checkbox_is_not_ticked_for_the_user(self):
        from django import forms

        class Form(forms.Form):
            path = forms.CharField()
            confirm = forms.BooleanField(required=True)

        with self.assertRaisesRegex(batch_export.CannotFillForm, 'confirm'):
            batch_export.default_form_data(Form(), '/x')

    def test_summary_is_utf8(self):
        self.box_task.name = 'Pasient Ø1'
        self.box_task.save()
        # The server's locale decides the default encoding, so it must be given explicitly.
        with mock.patch('common.batch_export.open', wraps=open, create=True) as opened:
            results = batch_export.export_tasks([self.box_task], self.out)
        self.assertEqual(results[0]['status'], 'ok')
        self.assertEqual(opened.call_args.kwargs.get('encoding'), 'utf-8')
        with open(os.path.join(self.out, 'summary.csv'), encoding='utf-8') as f:
            self.assertIn('Pasient Ø1', f.read())

    def test_single_task_export_copies_images_only_when_asked(self):
        from common.exporter import find_all_exporters
        exporter = find_all_exporters(Task.BRONCHOSCOPY_BOUNDING_BOX)[0]()
        exporter.task = self.box_task
        data = {'path': self.out, 'subjects': [str(self.sequence.subject.id)]}
        form = exporter.get_form(data=data)
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(exporter.export(form), (True, self.out))
        form = exporter.get_form(data=dict(data, copy_images='on'))
        self.assertTrue(form.is_valid(), form.errors)
        with self.assertRaises(FileNotFoundError):
            exporter.export(form)


class SeveralExportersTests(ExportTasksTestCase):
    """Classification has three exporters (two of them need settings chosen by hand);
    cardiac PLAX has two that can both run with defaults."""

    def setUp(self):
        super().setUp()
        dataset = Dataset.objects.get(name='Bronchoscopy')
        self.classification = self.make_task('Echo classification', Task.CLASSIFICATION, dataset)
        self.plax = self.make_task('Echo PLAX', Task.CARDIAC_PLAX_SEGMENTATION, dataset)

    def names(self, task_type):
        return [batch_export.exporter_name(c) for c in batch_export.exporters_for(task_type)]

    def test_default_exporter_first(self):
        self.assertEqual(self.names(Task.CLASSIFICATION)[0], 'Default image classification exporter')
        self.assertEqual(len(self.names(Task.CLASSIFICATION)), 3)
        self.assertEqual(self.names(Task.CARDIAC_PLAX_SEGMENTATION),
                         ['Default cardiac PLAX segmentation exporter', 'Cardiac PLAX point exporter'])

    def test_find_exporter(self):
        find = batch_export.find_exporter
        self.assertEqual(batch_export.exporter_name(find(Task.CLASSIFICATION, 'hdf5')),
                         'Cardiac examinations classification exporter (HDF5)')
        # An exact name wins over containing it.
        self.assertEqual(batch_export.exporter_name(find(Task.CLASSIFICATION, 'Cardiac examinations classification exporter')),
                         'Cardiac examinations classification exporter')
        with self.assertRaisesRegex(ValueError, 'More than one'):
            find(Task.CLASSIFICATION, 'cardiac')
        with self.assertRaisesRegex(ValueError, 'No exporter'):
            find(Task.CLASSIFICATION, 'nothing')

    def test_uses_default_exporter_without_choice(self):
        results = batch_export.export_tasks([self.plax], self.out)
        self.assertEqual((results[0]['status'], results[0]['exporter']),
                         ('ok', 'Default cardiac PLAX segmentation exporter'), results)
        # (The default classification exporter is picked too, but it is broken on its own:
        # it uses the removed ProcessedImage model. It is then reported as failed.)
        results = batch_export.export_tasks([self.classification], self.out)
        self.assertEqual((results[0]['status'], results[0]['exporter']),
                         ('failed', 'Default image classification exporter'))

    def test_chosen_exporter_is_used(self):
        results = batch_export.export_tasks([self.plax], self.out,
                                            {Task.CARDIAC_PLAX_SEGMENTATION: 'Cardiac PLAX point exporter'})
        self.assertEqual((results[0]['status'], results[0]['exporter']), ('ok', 'Cardiac PLAX point exporter'))

    def test_forms_needing_settings_are_skipped(self):
        for name, reason in [('Cardiac examinations classification exporter', 'several subject/dataset lists'),
                             ('Cardiac examinations classification exporter (HDF5)', 'options that must be chosen')]:
            results = batch_export.export_tasks([self.classification, self.box_task], self.out,
                                                {Task.CLASSIFICATION: name})
            self.assertEqual([r['status'] for r in results], ['skipped', 'ok'], results)
            self.assertIn(reason, results[0]['message'])
            self.assertIn('export this task on its own', results[0]['message'])
            self.assertFalse(os.path.exists(os.path.join(self.out, 'Echo classification')))

    def test_unknown_exporter_writes_nothing(self):
        with self.assertRaises(ValueError):
            batch_export.export_tasks([self.classification], self.out, {Task.CLASSIFICATION: 'nothing'})
        self.assertEqual(os.listdir(self.out), [])


class ExportTasksViewTests(ExportTasksTestCase):

    def setUp(self):
        super().setUp()
        self.client.force_login(self.user)

    def test_index_has_checkboxes(self):
        response = self.client.get(reverse('index'))
        self.assertContains(response, 'name="task" value="%d"' % self.box_task.id)
        self.assertContains(response, 'Export selected')

    def test_confirm_then_export(self):
        ids = [self.box_task.id, self.subseq_task.id]
        response = self.client.post(reverse('export_tasks'), {'task': ids})
        self.assertContains(response, 'Export 2 tasks')
        self.assertFalse(os.path.exists(os.path.join(self.out, 'summary.csv')))

        response = self.client.post(reverse('export_tasks'), {'task': ids, 'path': self.out, 'run': 'Export'})
        self.assertRedirects(response, reverse('export_tasks_result'))
        os.remove(os.path.join(self.out, 'summary.csv'))
        # Reloading the result page shows the result again without exporting again.
        response = self.client.get(reverse('export_tasks_result'))
        self.assertContains(response, 'All OK')
        self.assertFalse(os.path.exists(os.path.join(self.out, 'summary.csv')))
        batch_export.export_tasks([self.box_task, self.subseq_task], self.out)
        self.assertEqual(set(self.summary()), {'P001 boxes', 'P001 subsequence'})
        # The path is remembered for next time.
        response = self.client.post(reverse('export_tasks'), {'task': ids})
        self.assertContains(response, 'value="%s"' % self.out)

    def test_exporter_choice_for_types_with_several(self):
        dataset = Dataset.objects.get(name='Bronchoscopy')
        classification = self.make_task('Echo classification', Task.CLASSIFICATION, dataset)
        ids = [self.box_task.id, classification.id]
        response = self.client.post(reverse('export_tasks'), {'task': ids})
        self.assertContains(response, 'name="exporter:classification"')
        self.assertNotContains(response, 'name="exporter:bronchoscopy_bounding_box"')
        self.assertContains(response, '<option value="Default image classification exporter" selected>')
        self.assertContains(response, '(HDF5) (export one by one: needs settings)')

        response = self.client.post(reverse('export_tasks'), {
            'task': ids, 'path': self.out, 'run': 'Export',
            'exporter:classification': 'Cardiac examinations classification exporter (HDF5)'}, follow=True)
        self.assertContains(response, '1 not exported')
        self.assertEqual(self.summary()['Echo classification']['status'], 'skipped')
        self.assertEqual(self.summary()['P001 boxes']['status'], 'ok')

    def test_result_page_without_export(self):
        response = self.client.get(reverse('export_tasks_result'))
        self.assertRedirects(response, reverse('index'), fetch_redirect_response=False)

    def test_no_tasks_selected(self):
        response = self.client.post(reverse('export_tasks'), {})
        self.assertRedirects(response, reverse('index'), fetch_redirect_response=False)
        response = self.client.post(reverse('export_tasks'), {'task': ['abc']})
        self.assertRedirects(response, reverse('index'), fetch_redirect_response=False)

    def test_folder_that_cannot_be_created(self):
        blocker = os.path.join(self.out, 'file')
        open(blocker, 'w').close()
        response = self.client.post(reverse('export_tasks'), {
            'task': [self.box_task.id], 'path': os.path.join(blocker, 'sub'), 'run': 'Export'})
        self.assertContains(response, 'Could not create the folder')

    def test_not_for_annotators(self):
        annotator = User.objects.create_user('annotator', password='x')
        self.client.force_login(annotator)
        self.client.post(reverse('export_tasks'), {
            'task': [self.box_task.id], 'path': self.out, 'run': 'Export'})
        self.assertFalse(os.path.exists(os.path.join(self.out, 'summary.csv')))


class ExportTasksCommandTests(ExportTasksTestCase):

    def test_filter_by_type(self):
        call_command('export_tasks', self.out, '--type', Task.BRONCHOSCOPY_BOUNDING_BOX, stdout=open(os.devnull, 'w'))
        self.assertEqual(set(self.summary()), {'P001 boxes'})

    def test_filter_by_name_and_id(self):
        call_command('export_tasks', self.out, '--name', 'subseq', '--name', 'nothing', stdout=open(os.devnull, 'w'))
        self.assertEqual(set(self.summary()), {'P001 subsequence'})
        call_command('export_tasks', self.out, '--task', str(self.box_task.id), stdout=open(os.devnull, 'w'))
        self.assertEqual(set(self.summary()), {'P001 boxes'})

    def test_needs_a_filter_or_all(self):
        with self.assertRaises(CommandError):
            call_command('export_tasks', self.out)
        call_command('export_tasks', self.out, '--all', stdout=open(os.devnull, 'w'))
        self.assertEqual(set(self.summary()), {'P001 boxes', 'P001 subsequence'})

    def test_exporter_option(self):
        dataset = Dataset.objects.get(name='Bronchoscopy')
        self.make_task('Echo PLAX', Task.CARDIAC_PLAX_SEGMENTATION, dataset)
        call_command('export_tasks', self.out, '--name', 'plax',
                     '--exporter', 'cardiac_plax_segmentation=point', stdout=open(os.devnull, 'w'))
        self.assertEqual(self.summary()['Echo PLAX']['exporter'], 'Cardiac PLAX point exporter')
        with self.assertRaisesRegex(CommandError, 'TYPE=NAME'):
            call_command('export_tasks', self.out, '--all', '--exporter', 'point')
        with self.assertRaisesRegex(CommandError, 'None of the selected tasks'):
            call_command('export_tasks', self.out, '--all', '--exporter', 'classification=cardiac')
        self.make_task('Echo classification', Task.CLASSIFICATION, dataset)
        with self.assertRaisesRegex(CommandError, 'More than one'):
            call_command('export_tasks', self.out, '--all', '--exporter', 'classification=cardiac')

    def test_failure_gives_error(self):
        with mock.patch.object(batch_export, 'export_task', return_value=('failed', 'x', 'boom')):
            with self.assertRaises(CommandError):
                call_command('export_tasks', self.out, '--all', stdout=open(os.devnull, 'w'))
