# -*- coding: utf-8 -*-
# DDIN: Domain-aware Disentangled Interaction Network for Multimodal Fake News Detection (accepted by WISE 2026)

import ast
import io
import logging
import os
from pathlib import Path
import pickle
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import pandas as pd
import torch
from utils.cache import cache_directory
from utils.features import save_features, read_features
from utils.official import verify_files
from utils.partition import paper_split
from utils.utils import Recorder, Averager, batch2dict, calculate_metrics, clipdata2gpu, model_inputs
from model.training import save_state
from verify.boundary import workspace

class ProtocolTests(unittest.TestCase):
    def test_default_entry_runs_the_complete_four_seed_grid(self):
        import main
        with patch.object(sys, "argv", ["main.py"]), patch.object(main, "Run"), patch.object(main, "run_seeds", return_value={}) as sweep, redirect_stdout(io.StringIO()):
            main.main()
        self.assertEqual(sweep.call_args.args[1], [42, 52, 3047, 3407])

    def test_single_gpu_selection(self):
        from run import HARDWARE, select_gpu
        self.assertEqual(HARDWARE, {'gpu': 'NVIDIA GeForce RTX 4090', 'gpu_count': 1, 'device': 'cuda:0'})
        self.assertEqual(select_gpu(' 3 '), '3')
        self.assertEqual(select_gpu('-1'), '-1')
        with self.assertRaisesRegex(ValueError, 'one GPU'):
            select_gpu('0,1')

    def test_seed_summary_averages_metrics_without_pooling_predictions(self):
        from run import SEEDS, seed_summary
        rows = [{"seed": seed, "metrics": {"metric": value, "domain": {"auc": None}}, "protocol": {"inputs": "fixed"}} for seed, value in zip(SEEDS, (0.2, 0.4, 0.6, 0.8))]
        result = seed_summary(rows)
        self.assertAlmostEqual(result["metrics"]["metric"]["mean"], 0.5)
        self.assertAlmostEqual(result["metrics"]["metric"]["sample_std"], 0.2581988897471611)
        self.assertIsNone(result["metrics"]["domain.auc"]["mean"])
        self.assertEqual(result["metrics"]["domain.auc"]["undefined_seeds"], list(SEEDS))
        for bad in (rows[:-1], rows + [rows[0]], [{**row, "protocol": {}} if index == 1 else row for index, row in enumerate(rows)], [{**row, "metrics": {"metric": float("nan")}} if index == 1 else row for index, row in enumerate(rows)]):
            with self.assertRaises(ValueError):
                seed_summary(bad)

    def test_seed_summary_rejects_invalid_metric_values_and_ambiguous_paths(self):
        from run import SEEDS, seed_summary
        rows = [{'seed': seed, 'metrics': {'metric': 0.5}, 'protocol': {}} for seed in SEEDS]
        invalid = (None, [], 0.5, {}, {'metric': True}, {'metric': '0.5'}, {'metric': [0.5]}, {'metric': complex(0.5)}, {'metric': 10 ** 1000}, {'metric': float('inf')}, {'domain': {}}, {'': 0.5}, {1: 0.5}, {'domain.auc': 0.5, 'domain': {'auc': 0.6}})
        for metric in invalid:
            with self.subTest(metrics=metric), self.assertRaises(ValueError):
                seed_summary([{**row, 'metrics': metric} if index == 0 else row for index, row in enumerate(rows)])

    def test_seed_summary_requires_identical_metric_paths_and_preserves_explicit_nulls(self):
        from run import SEEDS, seed_summary
        rows = [{'seed': seed, 'metrics': {'metric': 0.5, 'auc': None if index == 0 else 0.75}, 'protocol': {}} for index, seed in enumerate(SEEDS)]
        result = seed_summary(rows)
        self.assertIsNone(result['metrics']['auc']['mean'])
        self.assertEqual(result['metrics']['auc']['undefined_seeds'], [42])
        for metrics in ({'metric': 0.5}, {'metric': 0.5, 'auc': {'mean': 0.75}}):
            with self.subTest(metrics=metrics), self.assertRaisesRegex(ValueError, 'same metric'):
                seed_summary([{**row, 'metrics': metrics} if index == 1 else row for index, row in enumerate(rows)])

    def test_seed_runner_freezes_annotations_and_isolates_outputs(self):
        from run import SEEDS, run_seeds
        with workspace() as root:
            paths = [root / (name + ".csv") for name in ("train", "val", "test")]
            for path in paths:
                path.write_text("fixed annotations", encoding="ascii")
            runner = SimpleNamespace(train_path=str(paths[0]), val_path=str(paths[1]), test_path=str(paths[2]), main=Mock(side_effect=[({"metric": value},) for value in (0.2, 0.4, 0.6, 0.8)]))
            output = root / "models"
            config = {"save_param_dir": str(output), "model_name": "DDIN", "dataset": "weibo", "use_cuda": False}
            with patch("run.Run", return_value=runner) as driver:
                result = run_seeds(config)
            self.assertEqual([item.args[0]["seed"] for item in driver.call_args_list], list(SEEDS))
            self.assertEqual(len({item.args[0]["save_param_dir"] for item in driver.call_args_list}), 4)
            self.assertAlmostEqual(result["metrics"]["metric"]["mean"], 0.5)
            self.assertTrue((output / "summary.json").is_file())
            for seed in SEEDS:
                self.assertTrue((output / ("seed" + str(seed)) / "DDIN" / "result.json").is_file())
            def changed():
                paths[0].write_text("changed annotations", encoding="ascii")
                return ({"metric": 1.0},)
            runner.main.side_effect = changed
            config["save_param_dir"] = str(root / "changed")
            with patch("run.Run", return_value=runner), self.assertRaisesRegex(ValueError, "changed"):
                run_seeds(config)
            self.assertFalse((root / "changed" / "summary.json").exists())

    def test_resnet_downloads_follow_a_relocated_project_cache(self):
        from model.layers import image_extractor
        from torchvision.models import resnet18, ResNet18_Weights
        state = resnet18(weights=None).state_dict()
        previous = Path.cwd()
        with workspace() as root:
            destinations = [(root / name).resolve() for name in ('first', 'relocated')]
            def download(model_dir, **kwargs):
                self.assertFalse(Path(model_dir).is_absolute())
                target = Path(model_dir)
                target.mkdir(parents=True, exist_ok=True)
                (target / 'cached.pth').write_bytes(b'cached weights')
                return state
            try:
                for destination in destinations:
                    destination.mkdir()
                    os.chdir(destination)
                    with patch.object(ResNet18_Weights.IMAGENET1K_V1, 'get_state_dict', side_effect=download):
                        model = image_extractor(8)
                    self.assertEqual(model.img_fc.out_features, 8)
                    self.assertTrue((Path(cache_directory('torch')) / 'cached.pth').is_file())
            finally:
                os.chdir(previous)

    def test_resnet_keeps_its_pretrained_weights_with_a_relative_cache(self):
        source = ast.parse(Path('model/layers.py').read_text(encoding='utf-8'))
        node = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == 'image_extractor')
        backbone = torch.nn.Module()
        for name in ('conv1', 'bn1', 'relu', 'layer1', 'layer2', 'layer3', 'layer4'):
            setattr(backbone, name, torch.nn.Identity())
        backbone.inplanes = 4
        backbone.load_state_dict = Mock()
        parameters = {'pretrained': torch.ones(1)}
        weights = SimpleNamespace(get_state_dict=Mock(return_value=parameters))
        constructor = Mock(return_value=backbone)
        namespace = {'torch': torch, 'F': torch.nn.functional, 'resnet18': constructor, 'ResNet18_Weights': SimpleNamespace(IMAGENET1K_V1=weights), 'cache_directory': cache_directory}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'layers.py', 'exec'), namespace)
        namespace['image_extractor'](out_channels=4)
        constructor.assert_called_once_with(weights=None)
        backbone.load_state_dict.assert_called_once_with(parameters)
        options = weights.get_state_dict.call_args.kwargs
        self.assertFalse(Path(options['model_dir']).is_absolute())
        self.assertTrue(options['model_dir'].startswith('./model_weights/'))
        self.assertTrue(options['check_hash'])

    def test_remote_resume_uses_a_relative_cache_without_global_changes(self):
        from utils.misc import load_model
        model = Mock()
        state = {'model': {'weight': torch.ones(1)}}
        args = SimpleNamespace(resume='https://example.test/checkpoint.pth', eval=True)
        previous = torch.hub.get_dir()
        with patch('utils.misc.torch.hub.load_state_dict_from_url', return_value=state) as download, redirect_stdout(io.StringIO()):
            load_model(args, model)
        model.load_state_dict.assert_called_once_with(state['model'])
        self.assertFalse(Path(download.call_args.kwargs['model_dir']).is_absolute())
        self.assertTrue(download.call_args.kwargs['model_dir'].startswith('./model_weights/'))
        self.assertEqual(torch.hub.get_dir(), previous)

    def test_paper_defaults_reach_each_dataset_with_fixed_training_seeds(self):
        import main
        from run import Run
        filenames = {
            'weibo': ('train_origin.csv', 'val_origin.csv', 'test_origin.csv'),
            'weibo21': ('train_datasets.xlsx', 'val_datasets.xlsx', 'test_datasets.xlsx'),
            'finefake': ('train.csv', 'val.csv', 'test.csv')
        }
        for dataset, expected in filenames.items():
            for seed in (42, 52, 3047, 3407):
                with self.subTest(dataset=dataset, seed=seed):
                    arguments = ['main.py', '--dataset', dataset.upper(), '--seed', str(seed)]
                    with patch.object(sys, 'argv', arguments), patch.object(main, 'Run') as launch, patch.object(main, 'run_seeds', return_value={}) as sweep, redirect_stdout(io.StringIO()):
                        main.main()
                    config = launch.call_args.kwargs['config']
                    self.assertEqual((config['max_len'], config['weight_decay'], config['seed']), (128, 0.01, seed))
                    runner = Run(config)
                    self.assertEqual(tuple(Path(path).name for path in (runner.train_path, runner.val_path, runner.test_path)), expected)
                    sweep.assert_called_once_with(config, [seed])
                    launch.return_value.main.assert_not_called()

    def test_token_fusion_preserves_modalities_at_different_text_lengths(self):
        source = ast.parse(Path('model/layers.py').read_text(encoding='utf-8'))
        node = next(item for item in source.body if isinstance(item, ast.FunctionDef) and item.name == 'concat_tokens')
        namespace = {'torch': torch, 'F': torch.nn.functional}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'layers.py', 'exec'), namespace)
        fuse = namespace['concat_tokens']
        for image_length, text_length in ((197, 128), (197, 197), (128, 197)):
            with self.subTest(image=image_length, text=text_length):
                image = torch.randn(2, image_length, 4, requires_grad=True)
                text = torch.randn(2, text_length, 4, requires_grad=True)
                output = fuse(image, text)
                self.assertEqual(output.shape, (2, max(image_length, text_length), 8))
                torch.testing.assert_close(output[:, :image_length, :4], image, rtol=0, atol=0)
                torch.testing.assert_close(output[:, :text_length, 4:], text, rtol=0, atol=0)
                self.assertEqual(torch.count_nonzero(output[:, image_length:, :4]).item(), 0)
                self.assertEqual(torch.count_nonzero(output[:, text_length:, 4:]).item(), 0)
                output.sum().backward()
                torch.testing.assert_close(image.grad, torch.ones_like(image))
                torch.testing.assert_close(text.grad, torch.ones_like(text))
        with self.assertRaisesRegex(ValueError, 'aligned batches'):
            fuse(torch.zeros(2, 197, 4), torch.zeros(3, 128, 4))

    def test_finefake_ratio_and_membership_are_fixed_across_training_seeds(self):
        frame = pd.DataFrame({'text': ['article' + str(index) for index in range(100)], 'label': [index % 2 for index in range(100)]})
        with self.assertRaisesRegex(ValueError, 'fixed --seed'):
            paper_split(frame)
        first = paper_split(frame, seed=3407)
        second = paper_split(frame.sample(frac=1, random_state=42).sort_index(), seed=3407)
        relabeled = paper_split(frame.assign(label=frame.index % 3 == 0), seed=3407)
        self.assertEqual([len(first[name]) for name in ('train', 'val', 'test')], [60, 20, 20])
        for name in first:
            self.assertEqual(first[name].index.tolist(), second[name].index.tolist())
            self.assertEqual(first[name].index.tolist(), relabeled[name].index.tolist())

    def test_finefake_released_rows_and_recorded_membership_are_immutable(self):
        from utils.fsplit import prepare
        frame = pd.DataFrame({'text': ['a', 'b', 'c', 'd'], 'label': [0, 1, 0, 1],
                              'split': ['test', 'train', 'validation', 'test']})
        with workspace() as root:
            frame.to_pickle(root / 'FineFake.pkl')
            with self.assertRaisesRegex(ValueError, 'override'):
                prepare(root, seed=42)
            released = prepare(root)
            self.assertEqual(released['test']['source_ordinal'].tolist(), [0, 3])
            paths = {name: root / (name + '.csv') for name in released}
            verify_files('finefake', paths, root)
            released['test'].iloc[:1].to_csv(paths['test'], index=False)
            with self.assertRaisesRegex(ValueError, 'differ'):
                verify_files('finefake', paths, root)
            with self.assertRaises(FileExistsError):
                prepare(root)
        frame['subset'] = 'train'
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            paper_split(frame)
        with self.assertRaisesRegex(ValueError, 'relative'):
            paper_split(frame.drop(columns='subset').assign(image_path='../outside.png'))

    def test_explicit_source_roles_are_binding(self):
        frame = pd.DataFrame({'text': list('abcd'), 'label': [0, 1, 0, 1],
                              'Source_Split': ['test', 'train', 'dev', 'test']})
        parts = paper_split(frame)
        self.assertEqual(parts['val']['source_ordinal'].tolist(), [2])
        with self.assertRaisesRegex(ValueError, 'override'):
            paper_split(frame, seed=42)
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            paper_split(frame.assign(official_split='train'))

    def test_official_audit_rejects_empty_or_contradictory_assignments(self):
        with workspace() as root:
            with self.assertRaisesRegex(ValueError, 'named benchmark'):
                verify_files('weibo', {}, root)
            path = root / 'train.csv'
            (root / 'train_id.pickle').write_bytes(pickle.dumps(['001']))
            pd.DataFrame({'post_id': ['001'], 'source_split': ['test']}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'requested partition'):
                verify_files('weibo', {'train': path}, root)

    def test_weibo_checks_released_post_ids_for_every_partition(self):
        with workspace() as root:
            paths = {}
            for name, reference in [('train', 'train_id'), ('val', 'validate_id'), ('test', 'test_id')]:
                paths[name] = root / (name + '.csv')
                pd.DataFrame({'post_id': [name], 'content': [name], 'label': [0]}).to_csv(paths[name], index=False)
                (root / (reference + '.pickle')).write_bytes(pickle.dumps([name]))
            self.assertEqual(set(verify_files('weibo', paths, root)), set(paths))
            pd.DataFrame({'post_id': ['train'], 'content': ['train'], 'label': [0]}).to_csv(paths['test'], index=False)
            with self.assertRaisesRegex(ValueError, 'released test'):
                verify_files('weibo', paths, root)

    def test_weibo21_checks_the_released_annotation_partition(self):
        with workspace() as root:
            paths = {}
            for name in ('train', 'val', 'test'):
                frame = pd.DataFrame({'content': [name], 'label': [0]})
                paths[name] = root / (name + '.csv')
                frame.to_csv(paths[name], index=False)
                frame.to_pickle(root / (name + '.pkl'))
            verify_files('weibo21', paths, root)
            pd.DataFrame({'content': ['train'], 'label': [0]}).to_csv(paths['val'], index=False)
            with self.assertRaisesRegex(ValueError, 'released val'):
                verify_files('weibo21', paths, root)

    def test_released_reference_files_are_required(self):
        with workspace() as root, self.assertRaisesRegex(FileNotFoundError, 'reference partition'):
            verify_files('weibo', {'train': root / 'train.csv'}, root)

    def test_official_checks_reject_missing_released_rows(self):
        with workspace() as root:
            path = root / 'train.csv'
            frame = pd.DataFrame({'post_id': ['first', 'second'], 'content': ['first', 'second'], 'label': [0, 1]})
            frame.iloc[:1].to_csv(path, index=False)
            (root / 'train_id.pickle').write_bytes(pickle.dumps(['first', 'second']))
            with self.assertRaisesRegex(ValueError, 'released train'):
                verify_files('weibo', {'train': path}, root)
            frame.to_pickle(root / 'train.pkl')
            with self.assertRaisesRegex(ValueError, 'released train'):
                verify_files('weibo21', {'train': path}, root)

    def test_weibo21_applies_the_upstream_undetermined_category_filter(self):
        with workspace() as root:
            path = root / 'train.csv'
            frame = pd.DataFrame({'content': ['included', 'excluded'], 'label': [0, 1], 'category': ['Technology', 'cannot determine']})
            frame.to_pickle(root / 'train.pkl')
            frame.iloc[:1].to_csv(path, index=False)
            self.assertEqual(set(verify_files('weibo21', {'train': path}, root)), {'train'})

    def test_weibo21_leakage_audit_uses_the_same_eligible_rows_as_loading(self):
        from utils.partition import audit_files
        with workspace() as root:
            paths = {}
            for name in ('train', 'val', 'test'):
                paths[name] = root / (name + '.csv')
                pd.DataFrame({'content': [name, 'excluded shared text'], 'label': [0, 1], 'category': ['Technology', 'undetermined']}).to_csv(paths[name], index=False)
            self.assertEqual(audit_files(paths, dataset='weibo21'), dict(train=1, val=1, test=1))
            with self.assertRaisesRegex(ValueError, 'leakage'):
                audit_files(paths)

    def test_bound_caches_require_the_requested_preprocessing_view(self):
        with workspace() as root:
            metadata, cache = root / 'train.csv', root / 'cache.pkl'
            metadata.write_text('text,label\nfirst,0\n', encoding='utf-8')
            save_features(cache, torch.zeros(1, 3, 2, 2), metadata, view='mae')
            with self.assertRaisesRegex(ValueError, 'view'):
                read_features(cache, [0], 1, metadata=metadata, require_binding=True, view='clip')

    def test_bound_caches_keep_all_original_annotation_rows(self):
        with workspace() as root:
            metadata, cache = root / 'train.csv', root / 'cache.pkl'
            metadata.write_text('text,label\nfirst,0\n,1\nthird,0\n', encoding='utf-8')
            save_features(cache, torch.zeros(2, 3, 2, 2), metadata)
            with self.assertRaisesRegex(ValueError, 'row count'):
                read_features(cache, [0, 2], 3, metadata=metadata, require_binding=True)

    def gossip(self, root, validation):
        source = ast.parse(__import__('pathlib').Path('model/gossip.py').read_text(encoding='utf-8'))
        node = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == 'Trainer')
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, content, **kwargs):
                return (self.value.expand_as(content),) * 4

        class Progress:
            def __init__(self, items):
                self.items = items

            def __iter__(self):
                return iter(self.items)

            def set_description(self, *args):
                pass

            def set_postfix(self, **kwargs):
                pass

        namespace = {'torch': torch, 'os': __import__('os'), 'logger': logging.getLogger('protocol'), 'Recorder': Recorder, 'Averager': Averager, 'save_state': save_state, 'clipdata2gpu': clipdata2gpu, 'batch2dict': batch2dict, 'model_inputs': model_inputs, 'calculate_metrics': calculate_metrics, 'tqdm': SimpleNamespace(tqdm=lambda items, **kwargs: Progress(items))}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'gossip.py', 'exec'), namespace)
        trainer = object.__new__(namespace['Trainer'])
        trainer.model = Model()
        trainer.use_cuda = False
        trainer.lr, trainer.weight_decay, trainer.early_stop, trainer.epoches = 0.001, 0, 1, 1
        trainer.train_loader, trainer.val_loader, trainer.test_loader = [{'content': torch.zeros(2), 'label': torch.tensor([0., 1.])}], ['val'], ['test']
        trainer.save_param_dir, trainer.category_dict, trainer.metric_key_for_early_stop = str(root), {}, 'metric'
        trainer.test = validation
        return trainer

    def test_holdout_loader_contract(self):
        from model.training import check_loaders
        trainer = SimpleNamespace(train_loader=[1], val_loader=[2], test_loader=[3], epoches=1)
        check_loaders(trainer)
        for bad in (trainer.train_loader, trainer.val_loader, None, []):
            trainer.test_loader = bad
            with self.assertRaises(ValueError):
                check_loaders(trainer)
        trainer.test_loader = [3]
        trainer.epoches = 0
        with self.assertRaises(ValueError):
            check_loaders(trainer)

    def test_label_and_split_metadata_never_reach_model_inputs(self):
        batch = dict(content=object(), clip_attention_mask=object(), label=object(), target=object(), split='test')
        self.assertEqual(model_inputs(batch), {key: batch[key] for key in ('content', 'clip_attention_mask')})
        self.assertIn('label', batch)
        for name in ('raw', 'social', 'domain', 'gossip', 'net', 'weibo', 'bert', 'clip'):
            tree = ast.parse(Path('model', name + '.py').read_text(encoding='utf-8'))
            trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Trainer')
            calls = [node for node in ast.walk(trainer) if isinstance(node, ast.Call) and ast.unparse(node.func) == 'self.model']
            self.assertGreaterEqual(len(calls), 2, name)
            for call in calls:
                self.assertEqual(len(call.keywords), 1, name)
                self.assertIsNone(call.keywords[0].arg, name)
                self.assertEqual(ast.unparse(call.keywords[0].value.func), 'model_inputs', name)

    def test_only_validation_can_select_checkpoints(self):
        for name in ('raw', 'social', 'domain', 'gossip', 'net', 'weibo', 'bert', 'clip'):
            tree = ast.parse(Path('model', name + '.py').read_text(encoding='utf-8'))
            cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Trainer')
            train = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'train')
            calls = [node for node in ast.walk(train) if isinstance(node, ast.Call) and ast.unparse(node.func) == 'self.test']
            self.assertEqual(sorted(ast.unparse(node.args[0]) for node in calls), ['self.test_loader', 'self.val_loader'], name)
            for loop in (node for node in ast.walk(train) if isinstance(node, (ast.For, ast.While))):
                self.assertNotIn('self.test_loader', ast.unparse(loop), name)

    def test_gossip_backbone_load_failures_stop_construction(self):
        source = ast.parse(Path("model/gossip.py").read_text(encoding="utf-8"))
        node = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == "MultiDomainPLEFENDModel")
        for failure in ("bert", "missing_mae", "mae", "clip"):
            with self.subTest(failure=failure):
                backbone = torch.nn.Linear(1, 1)
                bert = Mock(return_value=backbone, side_effect=OSError("interrupted") if failure == "bert" else None)
                mae = Mock(return_value=backbone, side_effect=OSError("interrupted") if failure == "mae" else None)
                clip = Mock(return_value=(backbone, None), side_effect=OSError("interrupted") if failure == "clip" else None)
                namespace = {"torch": torch, "nn": torch.nn, "logger": Mock(), "os": os, "cache_directory": cache_directory, "BertModel": SimpleNamespace(from_pretrained=bert), "mae": SimpleNamespace(mae_vit_base_patch16=mae), "load_from_name": clip}
                exec(compile(ast.Module(body=[node], type_ignores=[]), "gossip.py", "exec"), namespace)
                with patch("os.path.exists", return_value=failure != "missing_mae"), patch.object(torch, "load", return_value={"model": backbone.state_dict()}):
                    with self.assertRaisesRegex(RuntimeError, "backbone"):
                        namespace["MultiDomainPLEFENDModel"](768, [4], "weights/bert", "ViT-B-16", 320, 0.1, use_cuda=False)

    def test_gossip_backbone_errors_stop_forward_inference(self):
        source = ast.parse(Path("model/gossip.py").read_text(encoding="utf-8"))
        node = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == "MultiDomainPLEFENDModel")
        forward = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "forward")
        namespace = {"torch": torch, "logger": Mock()}
        exec(compile(ast.Module(body=[forward], type_ignores=[]), "gossip.py", "exec"), namespace)
        for failure in ("bert", "mae", "clip"):
            with self.subTest(failure=failure):
                model = SimpleNamespace(bert=Mock(return_value=SimpleNamespace(last_hidden_state=torch.ones(1, 3, 4))), image_model=Mock(), clip_model=Mock(), text_token_len_expected=3, image_token_len_expected=2, unified_dim=4)
                model.image_model.forward_ying.return_value = torch.ones(1, 2, 4)
                model.clip_model.encode_image.return_value = torch.ones(1, 512)
                model.clip_model.encode_text.return_value = torch.ones(1, 512)
                operation = model.bert if failure == "bert" else model.image_model.forward_ying if failure == "mae" else model.clip_model.encode_image
                operation.side_effect = OSError("interrupted")
                batch = {"content": torch.ones(1, 3, dtype=torch.long), "content_masks": torch.ones(1, 3), "image": torch.zeros(1, 3, 4, 4), "clip_image": torch.zeros(1, 3, 4, 4), "clip_text": torch.ones(1, 3, dtype=torch.long)}
                with self.assertRaisesRegex(RuntimeError, "forward failed") as caught:
                    namespace["forward"](model, **batch)
                self.assertEqual(str(caught.exception.__cause__), "interrupted")

    def test_gossip_cpu_training_and_evaluation_never_call_cuda(self):
        with workspace() as root:
            trainer = self.gossip(root, lambda loader: {"metric": 0.0, "acc": 0.0})
            trainer.train_loader[0]["category"] = torch.zeros(2, dtype=torch.long)
            with redirect_stdout(io.StringIO()), patch.object(torch.Tensor, "cuda", side_effect=AssertionError("Unexpected CUDA")):
                trainer.train()
                result = type(trainer).test(trainer, trainer.train_loader)
            self.assertEqual(result["acc"], 0.5)

    def test_gossip_rejects_nonfinite_loss_and_gradients_before_updates(self):
        for failure in ("loss", "gradient"):
            with self.subTest(failure=failure), workspace() as root:
                trainer = self.gossip(root, lambda loader: {"metric": 0.0})
                if failure == "loss":
                    trainer.model.forward = lambda content, **kwargs: (trainer.model.value.expand_as(content) * float("nan"),) * 4
                else:
                    trainer.model.value.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
                before = trainer.model.value.detach().clone()
                with redirect_stdout(io.StringIO()), self.assertLogs("protocol", level="ERROR"):
                    with self.assertRaisesRegex(RuntimeError, "Training batch failed"):
                        trainer.train()
                torch.testing.assert_close(trainer.model.value.detach(), before)
                self.assertFalse((root / "best_model.pth").exists())

    def test_gossip_evaluation_rejects_infinite_logits(self):
        with workspace() as root:
            trainer = self.gossip(root, lambda loader: {})
            trainer.model.forward = lambda content, **kwargs: (torch.full_like(content, float("inf")),) * 4
            batch = {"content": torch.zeros(2), "label": torch.tensor([0., 1.]), "category": torch.zeros(2, dtype=torch.long)}
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                type(trainer).test(trainer, [batch])

    def test_failed_validation_never_reuses_a_stale_checkpoint(self):
        with workspace() as root:
            (root / 'best_model.pth').write_bytes(b'old checkpoint')
            trainer = self.gossip(root, lambda loader: (_ for _ in ()).throw(ValueError('failed validation')))
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'Validation failed'):
                trainer.train()
            self.assertEqual((root / 'best_model.pth').read_bytes(), b'old checkpoint')

    def test_gossip_tests_only_after_validation_selects_a_checkpoint(self):
        with workspace() as root:
            calls = []
            def validate(loader):
                calls.append(loader[0])
                return {'metric': 0.0, 'acc': 0.0}
            trainer = self.gossip(root, validate)
            with redirect_stdout(io.StringIO()):
                trainer.train()
            self.assertEqual(calls, ['val', 'test'])
            self.assertTrue((root / 'best_model.pth').is_file())

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
