# -*- coding: utf-8 -*-
# DDIN: Domain-aware Disentangled Interaction Network for Multimodal Fake News Detection (accepted by WISE 2026)

from utils.cache import cache_directory
import os
import tqdm
import torch
import torch.nn as nn
from utils.utils import data2gpu, Averager, metrics, Recorder, clipdata2gpu, batch2dict, model_inputs
from utils.utils import metricsTrueFalse
import math
from contextlib import nullcontext
from .training import FGM, EMA, WarmupCosineAnnealingLR, save_state

class MultiScaleSemanticProjection(nn.Module):
    """Project semantic features through parallel channels at multiple scales."""

    def __init__(self, input_dim, output_dim, num_scales=3):
        super(MultiScaleSemanticProjection, self).__init__()
        self.num_scales = num_scales
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            ) for _ in range(num_scales)
        ])
        self.fusion = nn.Linear(output_dim * num_scales, output_dim)

    def forward(self, x):
        scale_features = [proj(x) for proj in self.projections]
        fused = torch.cat(scale_features, dim=-1)
        return self.fusion(fused)

class HierarchicalConflictSynergy(nn.Module):
    """Fuse conflict features across granularities with a Transformer block."""

    def __init__(self, hidden_dim, num_heads=4):
        super(HierarchicalConflictSynergy, self).__init__()
        from timm.models.vision_transformer import Block
        self.transformer_block = Block(
            dim=hidden_dim,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=nn.LayerNorm
        )

    def forward(self, conflict_ll, conflict_gl, conflict_gg):
        conflicts = torch.stack([conflict_ll, conflict_gl, conflict_gg], dim=1)
        synergized = self.transformer_block(conflicts)
        return synergized[:, 0], synergized[:, 1], synergized[:, 2]

class DomainAdaptiveWeighting(nn.Module):
    """Weight conflict signals using the news domain embedding."""

    def __init__(self, num_domains, hidden_dim):
        super(DomainAdaptiveWeighting, self).__init__()
        self.domain_embeddings = nn.Embedding(num_domains, hidden_dim)
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),  # Predict gates for the three conflict granularities.
            nn.Softmax(dim=-1)
        )

    def forward(self, domain_ids, conflict_ll, conflict_gl, conflict_gg):
        domain_emb = self.domain_embeddings(domain_ids)
        gates = self.gate_network(domain_emb)
        weighted_conflict = (
                gates[:, 0:1] * conflict_ll +
                gates[:, 1:2] * conflict_gl +
                gates[:, 2:3] * conflict_gg
        )
        return weighted_conflict, gates

class DDIN(nn.Module):
    """Detect multimodal fake news with domain-aware cross-modal interaction."""

    def __init__(self, bert_model_path, mae_model_path, clip_model_name,
                 num_domains=9, hidden_dim=768, num_classes=2, dropout=0.2):
        super(DDIN, self).__init__()
        # Load optional backbone dependencies only when constructing the model.
        import mae
        from transformers import BertModel
        from timm.models.vision_transformer import Block
        from cn_clip.clip import load_from_name
        if type(hidden_dim) is not int or hidden_dim < 8 or hidden_dim % 8 or type(num_domains) is not int or num_domains < 1:
            raise ValueError('Hidden dimension must be a positive multiple of eight; domains must be positive')
        self.dropout = dropout

        self.bert = BertModel.from_pretrained(bert_model_path, cache_dir=cache_directory('huggingface'))

        self.mae = mae.__dict__['mae_vit_base_patch16'](norm_pix_loss=False)
        checkpoint = torch.load(mae_model_path, map_location='cpu')
        self.mae.load_state_dict(checkpoint['model'], strict=False)
        # Exclude the no-gradient backbone from optimizer and EMA state.
        self.mae.requires_grad_(False)

        self.clip_model, _ = load_from_name(clip_model_name, device='cpu', download_root=cache_directory('clip'))

        self.text_local_proj = MultiScaleSemanticProjection(768, hidden_dim, num_scales=3)
        self.image_local_proj = MultiScaleSemanticProjection(768, hidden_dim, num_scales=3)
        self.text_global_proj = MultiScaleSemanticProjection(512, hidden_dim, num_scales=3)
        self.image_global_proj = MultiScaleSemanticProjection(512, hidden_dim, num_scales=3)

        self.gg_inconsistency = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.ll_cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.text_attention_proj = nn.Identity() if hidden_dim == 768 else nn.Linear(768, hidden_dim)
        self.image_attention_proj = nn.Identity() if hidden_dim == 768 else nn.Linear(768, hidden_dim)
        self.ll_inconsistency = nn.Sequential(
            nn.Conv1d(2, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.gl_cross_transformer = Block(
            dim=hidden_dim,
            num_heads=8,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=nn.LayerNorm
        )

        self.conflict_synergy = HierarchicalConflictSynergy(hidden_dim, num_heads=4)

        self.domain_weighting = DomainAdaptiveWeighting(num_domains, hidden_dim)

        self.final_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        self.classifier = nn.Linear(hidden_dim, num_classes)

        self.fusion_classifier = nn.Linear(hidden_dim, num_classes)
        self.image_classifier = nn.Linear(hidden_dim, num_classes)
        self.text_classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, content, content_masks, image, category, **kwargs):
        if (not isinstance(content_masks, torch.Tensor) or content_masks.ndim != 2 or not content_masks.numel()
                or content_masks.shape != content.shape or content_masks.is_complex()
                or not torch.all((content_masks == 0) | (content_masks == 1))):
            raise ValueError('Text mask must be a binary matrix aligned with the token input')
        text_mask = content_masks.bool()
        clip_text = kwargs.get('clip_text', content)
        clip_image = kwargs.get('clip_image', image)

        bert_output = self.bert(content, attention_mask=content_masks)
        text_local = bert_output.last_hidden_state

        with torch.no_grad():
            mae_output = self.mae.forward_encoder(image, mask_ratio=0)
            image_local = mae_output[0]

        text_global = self.clip_model.encode_text(clip_text)
        image_global = self.clip_model.encode_image(clip_image)

        text_count = text_mask.sum(dim=1).clamp_min(1)
        # Exclude padded text positions from local evidence.
        text_local_mean = text_local.masked_fill(~text_mask.unsqueeze(-1), 0).sum(dim=1) / text_count.unsqueeze(-1)
        text_local_proj = self.text_local_proj(text_local_mean)
        image_local_proj = self.image_local_proj(image_local.mean(dim=1))
        # Match pretrained embedding precision to the trainable projections.
        text_global_proj = self.text_global_proj(text_global.to(self.text_global_proj.fusion.weight.dtype))
        image_global_proj = self.image_global_proj(image_global.to(self.image_global_proj.fusion.weight.dtype))

        gg_concat = torch.cat([
            text_global_proj,
            image_global_proj,
            text_global_proj - image_global_proj
        ], dim=-1)
        conflict_gg = self.gg_inconsistency(gg_concat)

        _, attn_weights = self.ll_cross_attn(
            self.text_attention_proj(text_local), self.image_attention_proj(image_local), self.image_attention_proj(image_local)
        )
        attn_weights = attn_weights.masked_fill(~text_mask.unsqueeze(-1), 0)
        row_max = attn_weights.max(dim=-1)[0]
        col_max = attn_weights.max(dim=-2)[0]
        ll_features = torch.stack([row_max.sum(dim=1) / text_count, col_max.mean(dim=1)], dim=1)
        conflict_ll = self.ll_inconsistency(ll_features.unsqueeze(-1)).squeeze(-1)

        gl_concat = torch.stack([text_global_proj, image_local_proj], dim=1)
        conflict_gl = self.gl_cross_transformer(gl_concat).mean(dim=1)

        conflict_ll_syn, conflict_gl_syn, conflict_gg_syn = self.conflict_synergy(
            conflict_ll, conflict_gl, conflict_gg
        )

        adaptive_conflict, gate_weights = self.domain_weighting(
            category, conflict_ll_syn, conflict_gl_syn, conflict_gg_syn
        )

        fusion_input = torch.cat([
            text_global_proj,
            image_global_proj,
            adaptive_conflict,
            text_global_proj * image_global_proj  # interaction features
        ], dim=-1)
        fused_features = self.final_fusion(fusion_input)

        final_pred = self.classifier(fused_features)
        fusion_pred = self.fusion_classifier(adaptive_conflict)
        image_pred = self.image_classifier(image_global_proj)
        text_pred = self.text_classifier(text_global_proj)

        return final_pred, fusion_pred, image_pred, text_pred, \
            fused_features, adaptive_conflict, text_global_proj, image_global_proj

class AdaptiveContrastiveLoss(nn.Module):
    """Compare paired embeddings with stable log probabilities and excluded self-pairs."""

    def __init__(self, temperature=0.07):
        super(AdaptiveContrastiveLoss, self).__init__()
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Contrastive temperature must be finite and positive')
        self.temperature = temperature

    def forward(self, text_features, image_features, labels):
        if text_features.ndim != 2 or text_features.shape != image_features.shape or min(text_features.shape) < 1 or labels.numel() != len(text_features):
            raise ValueError('Contrastive features and labels must have matching nonempty batches')
        if not torch.isfinite(text_features).all() or not torch.isfinite(image_features).all():
            raise ValueError('Contrastive features must be finite')
        text_features = nn.functional.normalize(text_features, dim=-1)
        image_features = nn.functional.normalize(image_features, dim=-1)

        similarity = torch.matmul(text_features, image_features.T) / self.temperature

        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.T).float()
        pos_mask.fill_diagonal_(0.0)  # exclude self-pairs

        log_prob = similarity.log_softmax(dim=1)

        pos_sum = (log_prob * pos_mask).sum(dim=1)
        pos_count = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(pos_sum / pos_count).mean()

        return loss

class Trainer():
    def __init__(self, emb_dim, mlp_dims, bert, use_cuda, lr, dropout,
                 train_loader, val_loader, test_loader, category_dict,
                 weight_decay, save_param_dir, early_stop, epoches,
                 mae_model_path='./model_weights/mae_pretrain_vit_base.pth',
                 clip_model_name='ViT-B-16',
                 use_fgm=True, use_ema=True,
                 contrastive_weight=0.1, logger=None):
        if type(epoches) is not int or epoches < 1 or type(early_stop) is not int or early_stop < 1:
            raise ValueError('Epochs and early stopping patience must be positive integers')
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(contrastive_weight) or contrastive_weight < 0:
            raise ValueError('Learning rate and contrastive weight must be finite and valid')
        for name, loader in (('train', train_loader), ('validation', val_loader), ('test', test_loader)):
            if loader is None or len(loader) == 0:
                raise ValueError('The ' + name + ' loader must contain at least one batch')
        self.lr = lr
        self.weight_decay = weight_decay
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.early_stop = early_stop
        self.epoches = epoches
        self.category_dict = category_dict
        self.use_cuda = use_cuda
        self.save_param_dir = save_param_dir
        self.use_fgm = use_fgm
        self.use_ema = use_ema
        self.contrastive_weight = contrastive_weight

        num_domains = len(category_dict)
        self.model = DDIN(
            bert_model_path=bert,
            mae_model_path=mae_model_path,
            clip_model_name=clip_model_name,
            num_domains=num_domains,
            hidden_dim=emb_dim,
            num_classes=2,  # binary classification: fake vs real
            dropout=dropout
        )

        self.dropout = dropout

        if self.use_cuda:
            self.model = self.model.cuda()

        self.criterion = nn.CrossEntropyLoss()
        self.contrastive_loss = AdaptiveContrastiveLoss()

        bert_params = [param for param in self.model.bert.parameters() if param.requires_grad]
        other_params = [p for n, p in self.model.named_parameters()
                        if 'bert' not in n and p.requires_grad]

        self.optimizer = torch.optim.AdamW([
            {'params': bert_params, 'lr': lr * 0.1},
            {'params': other_params, 'lr': lr}
        ], weight_decay=weight_decay)

        self.scheduler = WarmupCosineAnnealingLR(
            self.optimizer,
            warmup_epochs=min(3, epoches),
            max_epochs=epoches,
            eta_min=min(1e-6, lr * 0.1)
        )

    def train(self, logger=None):
        from model.training import check_loaders
        check_loaders(self)
        if logger:
            logger.info('Start training...')

        os.makedirs(self.save_param_dir, exist_ok=True)

        fgm = FGM(self.model, epsilon=0.5) if self.use_fgm else None
        ema = EMA(self.model, decay=0.999) if self.use_ema else None

        recorder = Recorder(self.early_stop)

        for epoch in range(self.epoches):
            self.scheduler.step()
            self.model.train()
            avg_loss = Averager()
            avg_cls_loss = Averager()
            avg_con_loss = Averager()
            avg_adaptive_weight = Averager()

            train_iter = tqdm.tqdm(self.train_loader)
            for step, batch in enumerate(train_iter):
                batch_data = clipdata2gpu(batch) if self.use_cuda else batch2dict(batch)
                batch_label = batch_data['label']

                self.optimizer.zero_grad()

                final_pred, fusion_pred, image_pred, text_pred, \
                    fused_feat, adaptive_conflict, text_feat, image_feat = self.model(**model_inputs(batch_data))

                cls_loss = (
                        self.criterion(final_pred, batch_label) +
                        0.5 * self.criterion(fusion_pred, batch_label) +
                        0.3 * self.criterion(image_pred, batch_label) +
                        0.3 * self.criterion(text_pred, batch_label)
                )

                adaptive_con_loss = self.contrastive_loss(text_feat, image_feat, batch_label)
                batch_adaptive_weight = torch.tensor([self.contrastive_weight]).to(batch_label.device)

                loss = cls_loss + batch_adaptive_weight * adaptive_con_loss
                if not torch.isfinite(loss).all():
                    raise FloatingPointError('Training loss is nonfinite')
                loss.backward()

                if self.use_fgm and fgm:
                    # Accumulate adversarial gradients before restoring embeddings.
                    with fgm.perturb():
                        final_pred_adv, fusion_pred_adv, image_pred_adv, text_pred_adv, \
                            _, _, text_feat_adv, image_feat_adv = self.model(**model_inputs(batch_data))
                        cls_loss_adv = (
                                self.criterion(final_pred_adv, batch_label) +
                                0.5 * self.criterion(fusion_pred_adv, batch_label) +
                                0.3 * self.criterion(image_pred_adv, batch_label) +
                                0.3 * self.criterion(text_pred_adv, batch_label)
                        )
                        adaptive_con_loss_adv = self.contrastive_loss(text_feat_adv, image_feat_adv, batch_label)
                        loss_adv = cls_loss_adv + batch_adaptive_weight * adaptive_con_loss_adv
                        if not torch.isfinite(loss_adv).all():
                            raise FloatingPointError('Adversarial loss is nonfinite')
                        loss_adv.backward()

                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError('Training gradient is nonfinite')
                self.optimizer.step()
                if self.use_ema and ema:
                    ema.update()

                avg_loss.add(loss.item())
                avg_cls_loss.add(cls_loss.item())
                avg_con_loss.add(adaptive_con_loss.item())
                avg_adaptive_weight.add(batch_adaptive_weight.mean().item())

            current_lr_bert = self.optimizer.param_groups[0]['lr']
            current_lr_other = self.optimizer.param_groups[1]['lr']
            print(
                'Training Epoch {}; Total Loss: {:.4f}; Cls Loss: {:.4f}; Adaptive Con Loss: {:.4f}; Avg Weight: {:.4f}; LR_BERT: {:.2e}; LR_Other: {:.2e}'.format(
                    epoch + 1, avg_loss.item(), avg_cls_loss.item(), avg_con_loss.item(), avg_adaptive_weight.item(),
                    current_lr_bert, current_lr_other))

            with ema.average_parameters() if ema else nullcontext():
                results0, results1, results2, results3 = self.test(self.val_loader)

            mark = recorder.add(results0)
            if mark == 'save':
                with ema.average_parameters() if ema else nullcontext():
                    save_state(self.model, os.path.join(self.save_param_dir, 'parameter_DDIN.pkl'))
            elif mark == 'esc':
                break
            else:
                continue

        self.model.load_state_dict(torch.load(os.path.join(self.save_param_dir, 'parameter_DDIN.pkl'), map_location='cpu', weights_only=True))
        results0, results1, results2, results3 = self.test(self.test_loader)
        if logger:
            logger.info("start testing......")
            logger.info("test score: {}.".format(results0))
            logger.info("lr: {}, contrastive_weight: {}, avg test score: {}.\n\n".format(
                self.lr, self.contrastive_weight, results0))
        print(results0)
        return results0, results1, results2, results3

    def test(self, dataloader):
        pred0 = []
        pred1 = []
        pred2 = []
        pred3 = []
        label = []
        category = []
        self.model.eval()
        data_iter = tqdm.tqdm(dataloader)
        for step_n, batch in enumerate(data_iter):
            with torch.no_grad():
                batch_data = clipdata2gpu(batch) if self.use_cuda else batch2dict(batch)
                batch_label = batch_data['label']
                batch_category = batch_data['category']
                final_label_pred_list, fusion_label_pred_list, image_label_pred_list, text_label_pred_list, _, _, _, _ = self.model(
                    **model_inputs(batch_data))

                label.extend(batch_label.detach().cpu().numpy().tolist())
                pred0.extend(torch.softmax(final_label_pred_list, dim=-1)[:, 1].detach().cpu().numpy().tolist())
                pred1.extend(torch.softmax(fusion_label_pred_list, dim=-1)[:, 1].detach().cpu().numpy().tolist())
                pred2.extend(torch.softmax(image_label_pred_list, dim=-1)[:, 1].detach().cpu().numpy().tolist())
                pred3.extend(torch.softmax(text_label_pred_list, dim=-1)[:, 1].detach().cpu().numpy().tolist())
                category.extend(batch_category.detach().cpu().numpy().tolist())

        return metrics(label, pred0, category, self.category_dict), \
            metrics(label, pred1, category, self.category_dict), \
            metrics(label, pred2, category, self.category_dict), \
            metrics(label, pred3, category, self.category_dict)

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
