from pnet import ReactomeNetwork, GenesetNetwork, pnet_loader, CustomizedLinear
from util import util
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc
from torch.optim.lr_scheduler import StepLR
import numpy as np
import os
import warnings
from typing import Iterable
import pytorch_lightning as pl
import captum


def _build_optimizer(optimizer_name: str, parameters: Iterable[torch.nn.Parameter], lr: float,
                     weight_decay: float) -> optim.Optimizer:
    """
    Build an Adam or AdamW optimizer from a case-insensitive name.
    """
    name = optimizer_name.lower()
    if name == 'adam':
        return optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == 'adamw':
        return optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError("optimizer must be 'adam' or 'adamw', got {!r}".format(optimizer_name))


class PNET_Block(nn.Module):
    def __init__(self, gene_mask, pathway_mask, activation='tanh', batchnorm=False, gene_dropout=None, dropout=None):
        """
        Pathway level unit of deep network. Taking in connections from the gene level and the previous pathway level.
        Combines the two inputs by addition, applies a batchnorm, non-linearity and dropout before passing it to the
        higher order pathway level.
        :param gene_mask: np.array; binary adjacency matrix from gene level to pathways in layer
        :param pathway_mask: np.array; binary adjacency matrix from previous layer to pathways in current layer
        :param dropout: float; fraction of connections to randomly drop out, applied on layer output
        """
        super(PNET_Block, self).__init__()
        self.gene_layer = nn.Sequential(*CustomizedLinear.masked_activation(gene_mask, activation=activation, batchnorm=batchnorm, dropout=gene_dropout))
        self.pathway_layer = nn.Sequential(*CustomizedLinear.masked_activation(pathway_mask, activation=activation, batchnorm=batchnorm, dropout=dropout))

    def forward(self, x, genes):
        x_genes = self.gene_layer(genes)
        x_pathway = self.pathway_layer(x)
        return x_genes + x_pathway
    
    
class Regulatory_Block(nn.Module):
    def __init__(self, regulatory_mask, activation='tanh', batchnorm=False, gene_dropout=None, dropout=None):
        """
        Regulatory level unit of deep network. Taking in connections from the gene level and the previous pathway level.
        Combines the two inputs by addition, applies a batchnorm, non-linearity and dropout before passing it to the
        gene layer level.
        :param regulatory_mask: np.array; binary adjacency matrix from gene level to pathways in layer
        :param dropout: float; fraction of connections to randomly drop out, applied on layer output
        """
        super(Regulatory_Block, self).__init__()
        self.regulatory_layer = nn.Sequential(*CustomizedLinear.masked_activation(regulatory_mask, activation=activation, batchnorm=batchnorm, dropout=gene_dropout))

    def forward(self, x):
        x_regulatory = self.regulatory_layer(x)
        return x_regulatory + x


class PNET_NN(pl.LightningModule):
    def __init__(self, reactome_network, task, nbr_gene_inputs=1, output_dim=1, additional_dims=0, lr=1e-3,
                 weight_decay=1e-5, dropout=0.1, gene_dropout=0.1, input_dropout=0.5, activation='tanh', loss_fn=None,
                 random_network=False, fcnn=False, loss_weight=None,
                 aux_loss_weights=[2, 7, 20, 54, 148, 400], add_regulatory_layer=False, n_covariates=0,
                 optimizer='adam', l1_lambda=1e-5, group_lambda=1e-4, aux_loss_scale=0.5):
        super().__init__()
        self.reactome_network = reactome_network
        self.nbr_gene_inputs = nbr_gene_inputs
        self.output_dim = output_dim
        self.additional_dims =additional_dims
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.gene_dropout = gene_dropout
        self.input_dropout = input_dropout
        self.task = task
        self.loss_weight = loss_weight
        self.l1_lambda = l1_lambda
        self.group_lambda = group_lambda
        self.aux_loss_scale = aux_loss_scale
        if loss_fn is None:
            self.loss_fn = util.get_loss_function(task)
        else:
            self.loss_fn = loss_fn
        self.activation = activation
        self.interpret_flag = False
        self.regulatory_flag = add_regulatory_layer
        self.n_covariates = n_covariates
        self.optimizer_name = optimizer
        
        # Fetch connection masks from reactome network:
        if self.regulatory_flag:
            gene_masks, pathway_masks, input_mask, regulatory_mask = self.reactome_network.get_masks(self.nbr_gene_inputs, regulatory=True)
        else:
            gene_masks, pathway_masks, input_mask = self.reactome_network.get_masks(self.nbr_gene_inputs)
        if random_network:
            for gm in gene_masks:
                util.shuffle_connections(gm)
            for pm in pathway_masks:
                util.shuffle_connections(pm)
                
        if fcnn:
            gene_masks = [np.ones_like(gm) for gm in gene_masks]
            pathway_masks = [np.ones_like(gm) for gm in pathway_masks]
        
        self.num_pred_heads = len(gene_masks)
        
        # Prepare list of layers and list of predictions per layer:
        self.layers = nn.ModuleList()
        self.preds = nn.ModuleList()
        # Add input layer to aggregate all data modalities
        self.input_layer = nn.Sequential(*CustomizedLinear.masked_activation(input_mask, activation=self.activation, batchnorm=True, dropout=self.input_dropout))
        # Add regulatory layer if active
        if self.regulatory_flag:   
            self.regulatory_layer = Regulatory_Block(regulatory_mask, activation=self.activation, batchnorm=True,
                                                     gene_dropout=self.gene_dropout, dropout=self.dropout)
            self.regulatory_pred = nn.Sequential(*[nn.Linear(in_features=regulatory_mask.shape[0] + self.additional_dims, out_features=self.output_dim)])
            self.num_pred_heads += 1
        # Add first layer separately:
        self.first_gene_layer = nn.Sequential(*CustomizedLinear.masked_activation(gene_masks[0], activation=self.activation, batchnorm=True, dropout=self.gene_dropout))
        # Add blocks and prediction heads for each pathway level:
        for i in range(0, len(gene_masks) - 1):
            self.layers.append(PNET_Block(gene_masks[i + 1], pathway_masks[i], activation=self.activation, batchnorm=True,
                                          gene_dropout=self.gene_dropout, dropout=self.dropout))
            self.preds.append(
                nn.Sequential(*[nn.Linear(in_features=pathway_masks[i].shape[0] + self.additional_dims,
                                          out_features=self.output_dim)]))
        # Add final prediction layer:
        self.preds.append(nn.Sequential(*[nn.Linear(in_features=pathway_masks[len(gene_masks) - 1].shape[0] +
                                                                self.additional_dims, out_features=self.output_dim)]))
        # Weighting of the different prediction layers:
        self.attn = nn.Linear(in_features=(self.num_pred_heads) * self.output_dim, out_features=self.output_dim)
        # Covariate correction head:
        if self.n_covariates > 0:
            self.covariate_head = nn.Linear(in_features=self.output_dim + self.n_covariates,
                                            out_features=self.output_dim)
        # Auxiliary head weights aligned to the actual head count and normalized
        # so the combined auxiliary loss sums to aux_loss_scale (final head weighs 1.0).
        self.aux_loss_weights = self._finalize_aux_loss_weights(aux_loss_weights)

    def _finalize_aux_loss_weights(self, aux_loss_weights):
        """
        Normalize auxiliary prediction-head weights: relative proportions are kept,
        but the total is fixed at aux_loss_scale and the length always matches the
        number of prediction heads (noisy zip truncation when depths differ).
        """
        n_heads = self.num_pred_heads
        weights = list(aux_loss_weights) if aux_loss_weights is not None else []
        if len(weights) != n_heads:
            warnings.warn('aux_loss_weights has {} entries but the model has {} prediction heads; '
                          'falling back to geometric weights 1, 2, 4, ...'.format(len(weights), n_heads))
            weights = [2 ** i for i in range(n_heads)]
        total = float(sum(weights))
        if total <= 0:
            return [0.0] * n_heads
        return [float(w) / total * self.aux_loss_scale for w in weights]

    def sparsity_penalty(self):
        """
        Mask-weighted sparsity penalty over all CustomizedLinear layers.
        L1 term shrinks individual existing edges; group-lasso term penalizes the
        column of each input node (gene or pathway), zeroing whole node outputs.
        Masked-out entries contribute exactly zero, so network topology is preserved.
        """
        if self.l1_lambda == 0.0 and self.group_lambda == 0.0:
            return 0.0
        penalty = 0.0
        for module in self.modules():
            if isinstance(module, CustomizedLinear.CustomizedLinear):
                active = module.weight.abs() * module.mask
                penalty = penalty + self.l1_lambda * active.sum()
                if self.group_lambda > 0.0:
                    penalty = penalty + self.group_lambda * torch.sqrt(active.pow(2).sum(dim=0) + 1e-12).sum()
        return penalty

    def forward(self, x, additional_data, covariates=None):
        x = self.input_layer(x)
        y_hats = []
        
        # Apply regulatory layer and predict from it
        if self.regulatory_flag:
            x = self.regulatory_layer(x)
            x_cat = torch.concat([x, additional_data], dim=1)
            y_hats.append(self.regulatory_pred(x_cat))
        
        # Fix gene layer for downstream inputs
        genes = torch.clone(x)
        
        # Apply first gene to pathway layer and predict from it
        x = self.first_gene_layer(x)
        x_cat = torch.concat([x, additional_data], dim=1)
        y_hats.append(self.preds[0](x_cat))
        
        # Iterate through all other pathway layers
        for layer, pred in zip(self.layers, self.preds[1:]):
            x = layer(x, genes)
            x_cat = torch.concat([x, additional_data], dim=1)
            y_hats.append(pred(x_cat))
            
        # Generate final prediction by weighting all predictions
        y = self.attn(torch.concat(y_hats, dim=1))
        
        # Apply covariate correction only when this model was built with a covariate head
        if self.n_covariates > 0 and covariates is not None and covariates.shape[1] > 0:
            y = self.covariate_head(torch.concat([y, covariates], dim=1))
        
        # return only final prediction if in interpret mode or all predictions of all levels if in training
        if self.interpret_flag:
            return y
        else:
            return y, y_hats

    def step(self, who, batch, batch_nb):
        x, additional, covariates, y = batch
        pred_y, _ = self(x, additional, covariates)
        loss = F.cross_entropy(pred_y, y, reduction='mean')

        self.log(who + '_bce_loss', loss)
        return loss
    
    def predict_proba(self,  x, additional_data, threshold=0.5, covariates=None):
        logits, lower_level_logits = self.forward(x, additional_data, covariates)
        if self.task == 'BC':
            probabilities = torch.sigmoid(logits)
            return probabilities
        elif self.task == 'MC':
            softmax = nn.Softmax(dim=1)
            probabilities = softmax(logits)
            return probabilities
        else:
            raise Exception("Trying to calculate class probabilies with a regression model")
            return logits

    def predict(self,  x, additional_data, threshold=0.5, covariates=None):
        logits, lower_level_logits = self.forward(x, additional_data, covariates)
        if self.task == 'BC':
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities > threshold).float()
            return predictions
        elif self.task == 'MC':
            softmax = nn.Softmax(dim=1)
            probabilities = softmax(logits)
            _, predictions = probabilities.max(dim=1)
            binary_predictions = (probabilities > threshold).float()
            return binary_predictions
        else:
            return logits


    def training_step(self, batch, batch_nb):
        # REQUIRED
        loss = self.step('train', batch, batch_nb)
        return loss

    def validation_step(self, batch, batch_nb):
        loss = self.step('val', batch, batch_nb)
        return loss

    def test_step(self, batch, batch_nb):
        loss = self.step('test', batch, batch_nb)
        return loss

    def configure_optimizers(self):
        return _build_optimizer(self.optimizer_name, self.parameters(), self.lr, self.weight_decay)


    def deepLIFT(self, test_dataset, target_class=0):
        self.interpret_flag=True
        dl = captum.attr.DeepLift(self)
        inputs = self._interpret_inputs(test_dataset)
        has_covariates = len(inputs) > 2
        ig_attr = dl.attribute(inputs, target=target_class)
        gene_importances = pd.DataFrame(ig_attr[0].detach().numpy(),
                                        index=test_dataset.input_df.index,
                                        columns=test_dataset.input_df.columns)
        additional_importances = pd.DataFrame(ig_attr[1].detach().numpy(),
                                              index=test_dataset.additional_data.index,
                                              columns=test_dataset.additional_data.columns)
        self.gene_importances, self.additional_importances = gene_importances, additional_importances
        if has_covariates:
            self.covariate_importances = pd.DataFrame(ig_attr[2].detach().numpy(),
                                                      index=test_dataset.input_df.index,
                                                      columns=test_dataset.covariates_data.columns)
        self.interpret_flag=False
        return self.gene_importances, self.additional_importances
    
    def integrated_gradients(self, test_dataset, target_class=0):
        self.interpret_flag=True
        ig = captum.attr.IntegratedGradients(self)
        inputs = self._interpret_inputs(test_dataset)
        has_covariates = len(inputs) > 2
        if self.task == 'REG':
            ig_attr = ig.attribute(inputs, n_steps=50)
        else:
            ig_attr, delta = ig.attribute(inputs, return_convergence_delta=True, target=target_class)
        gene_importances = pd.DataFrame(ig_attr[0].detach().numpy(),
                                        index=test_dataset.input_df.index,
                                        columns=test_dataset.input_df.columns)
        additional_importances = pd.DataFrame(ig_attr[1].detach().numpy(),
                                              index=test_dataset.additional_data.index,
                                              columns=test_dataset.additional_data.columns)
        self.gene_importances, self.additional_importances = gene_importances, additional_importances
        if has_covariates:
            self.covariate_importances = pd.DataFrame(ig_attr[2].detach().numpy(),
                                                      index=test_dataset.input_df.index,
                                                      columns=test_dataset.covariates_data.columns)
        self.interpret_flag=False
        return self.gene_importances, self.additional_importances

    def _interpret_inputs(self, test_dataset):
        has_covariates = self.n_covariates > 0 and test_dataset.covariates.shape[1] > 0
        if has_covariates:
            return (test_dataset.x, test_dataset.additional, test_dataset.covariates)
        return (test_dataset.x, test_dataset.additional)

    def layerwise_importance(self, test_dataset, target_class=0):
        self.interpret_flag=True
        inputs = self._interpret_inputs(test_dataset)
        layer_importance_scores = []
        cond = captum.attr.LayerConductance(self, self.first_gene_layer)
        cond_vals = cond.attribute(inputs, target=target_class)
        cols = [self.reactome_network.pathway_encoding.set_index('ID').loc[col]['pathway'] for col in self.reactome_network.pathway_layers[0].index]
        cond_vals_genomic = pd.DataFrame(cond_vals.detach().numpy(),
                                         columns=cols,
                                         index=test_dataset.input_df.index)
        pathway_imp_by_target = cond_vals_genomic
        layer_importance_scores.append(pathway_imp_by_target)
        
        for i, level in enumerate(self.layers):
            cond = captum.attr.LayerConductance(self, level.pathway_layer)
            cond_vals = cond.attribute(inputs, target=target_class)
            cols = [self.reactome_network.pathway_encoding.set_index('ID').loc[col]['pathway'] for col in self.reactome_network.pathway_layers[i].columns]
            cond_vals_genomic = pd.DataFrame(cond_vals.detach().numpy(),
                                             columns=cols,
                                             index=test_dataset.input_df.index)
            pathway_imp_by_target = cond_vals_genomic
            layer_importance_scores.append(pathway_imp_by_target)
        self.interpret_flag=False
        return layer_importance_scores
    
    def layerwise_activation(self, test_dataset, target_class=0):
        self.interpret_flag=True
        inputs = self._interpret_inputs(test_dataset)
        layer_importance_scores = []
        for i, level in enumerate(self.layers):
            act = captum.attr.LayerActivation(self, level.pathway_layer)
            act_vals = act.attribute(inputs, attribute_to_layer_input=True)
            cols = [self.reactome_network.pathway_encoding.set_index('ID').loc[col]['pathway'] for col in self.reactome_network.pathway_layers[i].index]
            act_vals_genomic = pd.DataFrame(act_vals.detach().numpy(),
                                            columns=cols,
                                            index=test_dataset.input_df.index)
            pathway_imp_by_target = act_vals_genomic
            layer_importance_scores.append(pathway_imp_by_target)
        self.interpret_flag=False
        return layer_importance_scores
    
    def neuron_conductance(self, test_dataset, target_class=0):
        self.interpret_flag=True
        inputs = self._interpret_inputs(test_dataset)
        layer_importance_scores = []
        for i, level in enumerate(self.layers):
            neuron_cond = captum.attr.NeuronConductance(self, level.pathway_layer)
            neuron_cond_att = neuron_cond.attribute(inputs, target=target_class)
            
        self.interpret_flag=False    
    
    def gene_importance(self, test_dataset, target_class=0):
        self.interpret_flag=True
        inputs = self._interpret_inputs(test_dataset)
        cond = captum.attr.LayerConductance(self, self.input_layer)
        cond_vals = cond.attribute(inputs, target=target_class)
        cols = self.reactome_network.gene_list
        cond_vals_genomic = pd.DataFrame(cond_vals.detach().numpy(),
                                         columns=cols,
                                         index=test_dataset.input_df.index)
        gene_imp_by_target = cond_vals_genomic
        self.interpret_flag=False
        return gene_imp_by_target
    
    def regulatory_layer_importance(self, test_dataset, target_class=0):
        self.interpret_flag=True
        inputs = self._interpret_inputs(test_dataset)
        cond = captum.attr.LayerConductance(self, self.regulatory_layer.regulatory_layer)
        cond_vals = cond.attribute(inputs, target=target_class)
        cols = self.reactome_network.gene_list
        cond_vals_genomic = pd.DataFrame(cond_vals.detach().numpy(),
                                         columns=cols,
                                         index=test_dataset.input_df.index)
        gene_imp_by_target = cond_vals_genomic
        self.interpret_flag=False
        return gene_imp_by_target
    
    def interpret(self, test_dataset, plot=False):
        gene_feature_importances, additional_feature_importances = self.integrated_gradients(test_dataset)
        gene_importances = self.gene_importance(test_dataset)
        # layer_importance_scores = self.layerwise_importance(test_dataset)
        if self.regulatory_flag == True:
            regulatory_importances = self.regulatory_layer_importance(test_dataset)

        layer_importance_scores = self.layerwise_importance(test_dataset)
        
        gene_order = gene_importances.mean().sort_values(ascending=True).index
        if plot:
            plt.rcParams["figure.figsize"] = (6,8)
            gene_importances[list(gene_order[-20:])].plot(kind='box', vert=False)
            plt.savefig(plot+'/imp_genes.pdf')
        self.interpret_flag=False
        if self.regulatory_flag == True:
            return gene_feature_importances, additional_feature_importances, gene_importances, layer_importance_scores, regulatory_importances
        else: 
            return gene_feature_importances, additional_feature_importances, gene_importances, layer_importance_scores,


def _compute_loss(model, y_hat, y_hats, y):
    """
    Supervised loss over the final and all auxiliary heads. Loss functions reduce
    per sample (reduction='none'), so class weighting and averaging are explicit.
    """
    if model.loss_weight is not None:
        weight_ = model.loss_weight.to(y.device)[y.data.view(-1).long()].view_as(y)
        final_loss = (model.loss_fn(y_hat, y) * weight_).mean()
        aux_losses = [(model.loss_fn(y_h, y) * weight_).mean() * w
                      for y_h, w in zip(y_hats, model.aux_loss_weights)]
    else:
        final_loss = model.loss_fn(y_hat, y).mean()
        aux_losses = [model.loss_fn(y_h, y).mean() * w
                      for y_h, w in zip(y_hats, model.aux_loss_weights)]
    return final_loss + sum(aux_losses)


def fit(model, dataloader, optimizer, sparsity_scale=1.0):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    model.train()
    running_loss = 0.0
    running_sparsity = 0.0
    for batch in dataloader:
        gene_data, additional_data, covariates, y = batch
        gene_data, additional_data, covariates, y = gene_data.to(device, non_blocking=True), additional_data.to(device, non_blocking=True), covariates.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        y_hat, y_hats = model(gene_data, additional_data, covariates)
        loss = _compute_loss(model, y_hat, y_hats, y)
        penalty = model.sparsity_penalty() * sparsity_scale if sparsity_scale else 0.0
        (loss + penalty).backward()
        optimizer.step()
        running_loss += loss.item()
        if isinstance(penalty, torch.Tensor):
            running_sparsity += penalty.item()
    train_loss = running_loss/len(dataloader.dataset)
    sparsity_mean = running_sparsity/max(1, len(dataloader))
    return train_loss, sparsity_mean


def validate(model, dataloader):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            gene_data, additional_data, covariates, y = batch
            gene_data, additional_data, covariates, y = gene_data.to(device, non_blocking=True), additional_data.to(device, non_blocking=True), covariates.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y_hat, y_hats = model(gene_data, additional_data, covariates)
            loss = _compute_loss(model, y_hat, y_hats, y)
            running_loss += loss.item()
    loss = running_loss / len(dataloader.dataset)
    return loss


def train(model, train_loader, test_loader, save_path=None, lr=0.5e-3, weight_decay=1e-4, epochs=300, verbose=False,
          early_stopping=True, lr_scheduler=False, optimizer='adam', sparsity_warmup=50, sparsity_ramp=150):
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('We are sending to cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    model = model.to(device)
    optimizer = _build_optimizer(optimizer, model.parameters(), lr, weight_decay)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    
    # The EarlyStopper needs a path to save the best model.
    # If no save_path is provided, we won't use early stopping's model saving feature.
    # We can still use it for stopping criteria.
    # A better implementation might involve saving to a temporary file if no path is given.
    # For now, we require a path for saving the model with early stopping.
    if early_stopping and not save_path:
        # Create a temporary path if none is provided to satisfy EarlyStopper
        import tempfile
        import atexit
        temp_dir = tempfile.mkdtemp()
        save_path = os.path.join(temp_dir, 'temp_model.pt')
        # Cleanup the temporary directory on exit
        atexit.register(lambda: os.path.exists(temp_dir) and __import__('shutil').rmtree(temp_dir))
        warnings.warn(f"No save_path provided for early stopping. Using temporary path: {save_path}")

    early_stopper = util.EarlyStopper(save_path, patience=50, min_delta=0.01, verbose=verbose)
    best_model_state = None

    train_scores = []
    test_scores = []
    for epoch in range(epochs):
        # Linearly ramp the sparsity penalty from 0 to 1 after a supervised warmup.
        if epoch < sparsity_warmup:
            sparsity_scale = 0.0
        elif sparsity_ramp <= 0:
            sparsity_scale = 1.0
        else:
            sparsity_scale = min(1.0, (epoch - sparsity_warmup + 1) / sparsity_ramp)
        train_epoch_loss, sparsity_term = fit(model, train_loader, optimizer, sparsity_scale=sparsity_scale)
        test_epoch_loss = validate(model, test_loader)
        train_scores.append(train_epoch_loss)
        test_scores.append(test_epoch_loss)
        if lr_scheduler:
            scheduler.step()
        if verbose:
            print(f"Epoch {epoch + 1} of {epochs}")
            print("Train Loss: {}".format(train_epoch_loss))
            print("Test Loss: {}".format(test_epoch_loss))
            if sparsity_scale:
                print("Sparsity Penalty: {}".format(sparsity_term))
        if early_stopping:
            if early_stopper.early_stop(test_epoch_loss, model):
                print('Hit early stopping criteria')
                model.load_state_dict(torch.load(save_path))
                break

    return model, train_scores, test_scores


def evaluate_and_interpret(model, test_dataset, target_names):
    """
    Evaluates the model and performs interpretation, returning results without saving.
    """
    x_test = test_dataset.x
    additional_test = test_dataset.additional
    covariates_test = test_dataset.covariates
    y_test = test_dataset.y
    model.to('cpu')

    roc_auc_score = None
    prc_auc_score = None
    roc_curve_fig = None
    prc_curve_fig = None

    if model.task == 'BC' or model.task == 'MC':
        pred_proba = model.predict_proba(x_test, additional_test, covariates=covariates_test).detach()
        roc_auc_score, _ = util.get_auc(pred_proba, y_test, target_names)
        prc_auc_score, _ = util.get_auc_prc_fig(pred_proba, y_test, target_names)
        roc_curve_fig = None # Plots are now generated outside the loop
        prc_curve_fig = None

    gene_feature_importances, additional_feature_importances, gene_importances, layer_importance_scores = model.interpret(test_dataset)

    results = {
        'gene_feature_importances': gene_feature_importances,
        'additional_feature_importances': additional_feature_importances,
        'gene_importances': gene_importances,
        'layer_importance_scores': layer_importance_scores,
        'roc_auc_score': roc_auc_score,
        'prc_auc_score': prc_auc_score,
        'y_true': y_test,
        'pred_proba': pred_proba
    }
    return results


def save_evaluation(results, path):
    """
    Saves the evaluation and interpretation results to a specified path.
    """
    if not os.path.exists(path):
        os.makedirs(path)

    if results['roc_curve_fig']:
        results['roc_curve_fig'].savefig(path + '/roc_auc_curve.pdf')
        plt.close(results['roc_curve_fig'])

    if results['prc_curve_fig']:
        results['prc_curve_fig'].savefig(path + '/prc_auc_curve.pdf')
        plt.close(results['prc_curve_fig'])

    results['gene_feature_importances'].to_csv(path + '/gene_feature_importances.csv')
    results['additional_feature_importances'].to_csv(path + '/additional_feature_importances.csv')
    results['gene_importances'].to_csv(path + '/gene_importances.csv')
    for i, layer in enumerate(results['layer_importance_scores']):
        layer.to_csv(path + '/layer_{}_importances.csv'.format(i))


def evaluate_interpret_save(model, test_dataset, target_names, path):
    """
    Original function for evaluation, interpretation, and saving.
    Now calls the separated functions.
    """
    x_test = test_dataset.x
    additional_test = test_dataset.additional
    covariates_test = test_dataset.covariates
    y_test = test_dataset.y
    model.to('cpu')
    if model.task=='BC' or model.task=='MC':
        pred_proba = model.predict_proba(x_test, additional_test, covariates=covariates_test).detach()
        pred = model.predict(x_test, additional_test, covariates=covariates_test).detach()
        roc_auc_score = util.get_auc(pred_proba, y_test, target_names, save=path + '/roc_auc_curve.pdf')

        # Calculate and plot PRC curve
        if y_test.shape[1] == 1:  # Binary classification
            precision, recall, _ = precision_recall_curve(y_test, pred_proba)
            prc_auc_score = auc(recall, precision)

            plt.figure()
            plt.plot(recall, precision, label=f'PRC curve (area = {prc_auc_score:.2f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curve')
            plt.legend(loc="lower left")
            plt.savefig(path + '/prc_auc_curve.pdf')
            plt.close()
        else:  # Multiclass - not implemented for PRC curve plotting here
            prc_auc_score = util.get_auc_prc(pred_proba, y_test)

        f1_score = util.get_f1(pred, y_test)
        
    
        torch.save(pred_proba, path+'/prediction_probabilities.pt')
        torch.save(roc_auc_score, path+'/ROC_AUC.pt')
        torch.save(prc_auc_score, path+'/PRC_AUC.pt')
        torch.save(f1_score, path+'/F1.pt')
        
    gene_feature_importances, additional_feature_importances, gene_importances, layer_importance_scores = model.interpret(test_dataset)
    gene_feature_importances.to_csv(path+'/gene_feature_importances.csv')
    additional_feature_importances.to_csv(path+'/additional_feature_importances.csv')
    gene_importances.to_csv(path+'/gene_importances.csv')
    if hasattr(model, 'covariate_importances'):
        model.covariate_importances.to_csv(path+'/covariate_feature_importances.csv')
    for i, layer in enumerate(layer_importance_scores):
        layer.to_csv(path+'/layer_{}_importances.csv'.format(i))
    
    return gene_feature_importances, additional_feature_importances, gene_importances, layer_importance_scores, roc_auc_score, prc_auc_score if 'prc_auc_score' in locals() else None



def run(genetic_data, target, save_path=None, gene_set=None, additional_data=None, test_split=0.2,
        seed=None, dropout=0.2,input_dropout=0.5, lr=1e-3, weight_decay=1e-3, batch_size=64, epochs=400, verbose=False,
        early_stopping=True, train_inds=None, test_inds=None, random_network=False, fcnn=False, shuffle_labels=False,
        task=None, loss_fn=None, loss_weight=None, aux_loss_weights=[2, 7, 20, 54, 148, 400], drop_pathways=[],
        covariates=None, max_depth=6, trim=0, gene_dropout=0.1, optimizer='adam', num_workers=8,
        l1_lambda=1e-5, group_lambda=1e-4, aux_loss_scale=0.5, sparsity_warmup=50, sparsity_ramp=150, reactome_dir=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    if task is None:
        task = util.get_task(target)
    target = util.format_target(target, task)
    n_covariates = covariates.shape[1] if covariates is not None else 0
    train_dataset, test_dataset = pnet_loader.generate_train_test(
        genetic_data, target, gene_set, additional_data, test_split=test_split, seed=seed,
        train_inds=train_inds, test_inds=test_inds, shuffle_labels=shuffle_labels, covariates=covariates)
    
    reactome_network = ReactomeNetwork.ReactomeNetwork(train_dataset.get_genes(), pathways_to_drop=drop_pathways,
                                                       max_depth=max_depth, trim=trim, reactome_dir=reactome_dir)

    model = PNET_NN(reactome_network=reactome_network, task=task, nbr_gene_inputs=len(genetic_data), dropout=dropout,
                    additional_dims=train_dataset.additional_data.shape[1], lr=lr, weight_decay=weight_decay,
                    output_dim=target.shape[1], random_network=random_network, fcnn=fcnn, loss_fn=loss_fn,
                    loss_weight=loss_weight, input_dropout=input_dropout, gene_dropout=gene_dropout,
                    aux_loss_weights=aux_loss_weights, n_covariates=n_covariates, optimizer=optimizer,
                    l1_lambda=l1_lambda, group_lambda=group_lambda, aux_loss_scale=aux_loss_scale
                    )
    train_loader, test_loader = pnet_loader.to_dataloader(train_dataset, test_dataset, batch_size, num_workers=num_workers)
    model, train_scores, test_scores = train(model, train_loader, test_loader, save_path, lr, weight_decay, epochs, verbose,
                                             early_stopping, optimizer=optimizer,
                                             sparsity_warmup=sparsity_warmup, sparsity_ramp=sparsity_ramp)

    return model, train_scores, test_scores, train_dataset, test_dataset


def run_regulatory(genetic_data, target, save_path='../results/model', gene_set=None, additional_data=None,
                   test_split=0.2, seed=None, dropout=0.2, input_dropout=0.5, lr=1e-3,
                   weight_decay=1e-3, batch_size=64, epochs=400, verbose=False, early_stopping=True,
                   train_inds=None, test_inds=None, random_network=False, fcnn=False, task=None, loss_fn=None,
                   loss_weight=None, aux_loss_weights=[25, 2, 7, 20, 54, 148, 400], covariates=None,
                   max_depth=6, trim=0, gene_dropout=0.1, optimizer='adam', num_workers=8,
        l1_lambda=1e-5, group_lambda=1e-4, aux_loss_scale=0.5, sparsity_warmup=50, sparsity_ramp=150, reactome_dir=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    if task is None:
        task = util.get_task(target)
    target = util.format_target(target, task)
    n_covariates = covariates.shape[1] if covariates is not None else 0
    train_dataset, test_dataset = pnet_loader.generate_train_test(
        genetic_data, target, gene_set, additional_data, test_split=test_split, seed=seed,
        train_inds=train_inds, test_inds=test_inds, covariates=covariates)
    
    reactome_network = ReactomeNetwork.ReactomeNetwork(train_dataset.get_genes(), max_depth=max_depth, trim=trim, reactome_dir=reactome_dir)

    model = PNET_NN(reactome_network=reactome_network, task=task, nbr_gene_inputs=len(genetic_data), dropout=dropout,
                    additional_dims=train_dataset.additional_data.shape[1], lr=lr, weight_decay=weight_decay,
                    output_dim=target.shape[1], random_network=random_network, fcnn=fcnn, loss_fn=loss_fn,
                    loss_weight=loss_weight, input_dropout=input_dropout, gene_dropout=gene_dropout,
                    aux_loss_weights=aux_loss_weights, add_regulatory_layer=True, n_covariates=n_covariates,
                    optimizer=optimizer, l1_lambda=l1_lambda, group_lambda=group_lambda,
                    aux_loss_scale=aux_loss_scale
                    )
    train_loader, test_loader = pnet_loader.to_dataloader(train_dataset, test_dataset, batch_size, num_workers=num_workers)
    model, train_scores, test_scores = train(model, train_loader, test_loader, save_path, lr, weight_decay, epochs, verbose,
                                             early_stopping, optimizer=optimizer,
                                             sparsity_warmup=sparsity_warmup, sparsity_ramp=sparsity_ramp)
    return model, train_scores, test_scores, train_dataset, test_dataset


def run_geneset(genetic_data, target, geneset_path, num_layers=3, sparsity=0.9, save_path='../results/model',
                genes=None, additional_data=None, test_split=0.2, seed=None, dropout=0.2,
                input_dropout=0.5, lr=1e-3, weight_decay=1e-3, batch_size=64, epochs=400, verbose=False,
                early_stopping=True, train_inds=None, test_inds=None, random_network=False, fcnn=False, task=None,
                loss_fn=None, loss_weight=None, aux_loss_weights=[2, 7, 20, 54, 148, 400], covariates=None,
                gene_dropout=0.1, optimizer='adam', num_workers=8,
                l1_lambda=1e-5, group_lambda=1e-4, aux_loss_scale=0.5, sparsity_warmup=50, sparsity_ramp=150):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    if task is None:
        task = util.get_task(target)
    target = util.format_target(target, task)
    n_covariates = covariates.shape[1] if covariates is not None else 0
    train_dataset, test_dataset = pnet_loader.generate_train_test(
        genetic_data, target, genes, additional_data, test_split=test_split, seed=seed,
        train_inds=train_inds, test_inds=test_inds, covariates=covariates)
    
    geneset_network = GenesetNetwork.GenesetNetwork(train_dataset.get_genes(), path=geneset_path, num_layers=num_layers, sparsity=sparsity, trim=0)

    model = PNET_NN(reactome_network=geneset_network, task=task, nbr_gene_inputs=len(genetic_data), dropout=dropout,
                    additional_dims=train_dataset.additional_data.shape[1], lr=lr, weight_decay=weight_decay,
                    output_dim=target.shape[1], random_network=random_network, fcnn=fcnn, loss_fn=loss_fn,
                    loss_weight=loss_weight, input_dropout=input_dropout, gene_dropout=gene_dropout,
                    aux_loss_weights=aux_loss_weights, n_covariates=n_covariates, optimizer=optimizer,
                    l1_lambda=l1_lambda, group_lambda=group_lambda, aux_loss_scale=aux_loss_scale
                    )
    train_loader, test_loader = pnet_loader.to_dataloader(train_dataset, test_dataset, batch_size, num_workers=num_workers)
    model, train_scores, test_scores = train(model, train_loader, test_loader, save_path, lr, weight_decay, epochs, verbose,
                                             early_stopping, optimizer=optimizer,
                                             sparsity_warmup=sparsity_warmup, sparsity_ramp=sparsity_ramp)

    return model, train_scores, test_scores, train_dataset, test_dataset


def interpret(model, x, additional,  plots=False, savedir=''):
    '''
    Function to use DeepLift from Captum on PNET model structure. Generates overall feature importance and layerwise
    results.
    :param model: NN model to predict feature importance on. Assuming PNET structure
    :param data: PnetDataset; data object with samples to use gradients on.
    :return:
    '''
    if plots:
        if savedir:
            if not os.path.exists(savedir):
                os.makedirs(savedir)
        else:
            savedir = os.getcwd()
    feature_importance = dict()
    # Overall feature importance
    ig = IntegratedGradients(model)
    ig_attr, delta = ig.attribute((x, additional), return_convergence_delta=True)
    ig_attr_genomic, ig_attr_additional = ig_attr
    feature_importance['overall_genomic'] = ig_attr_genomic.detach().numpy()
    feature_importance['overall_clinical'] = ig_attr_additional.detach().numpy()
    if plots:
        visualize_importances(test_df.columns[:clinical_index],
                              np.mean(feature_importance['overall_clinical'], axis=0),
                              title="Average Feature Importances",
                              axis_title="Clinical Features")
        plt.savefig('/'.join([ savedir, 'feature_importance_overall_clinical.pdf']))

        visualize_importances(test_df.columns[clinical_index:],
                              np.mean(feature_importance['overall_genomic'], axis=0),
                              title="Average Feature Importances",
                              axis_title="Genomic Features")
        plt.savefig('/'.join([savedir, 'feature_importance_overall_genomic.pdf']))

    # Neurons feature importance
    layer_importance_scores = []
    for level in model.layers:
        cond = LayerConductance(model, level.activation)       # ReLU output of masked layer at each level
        cond_vals = cond.attribute((genomic_input, clinical_input))
        cond_vals_genomic = cond_vals.detach().numpy()
        layer_importance_scores.append(cond_vals_genomic)
    feature_importance['layerwise_neurons_genomic'] = layer_importance_scores
    if plots:
        for i, layer in enumerate(feature_importance['layerwise_neurons_genomic']):
            pathway_names = model.reactome_network.pathway_encoding.set_index('ID')
            pathway_names = pathway_names.loc[model.reactome_network.pathway_layers[i+1].index]['pathway']
            visualize_importances(pathway_names,
                                  np.mean(layer, axis=0),
                                  title="Neurons Feature Importances",
                                  axis_title="Pathway activation Features")
            plt.savefig('/'.join([savedir, 'pathway_neurons_layer_{}_importance.pdf'.format(i)]))

    return feature_importance


def visualize_importances(feature_names, importances, title="Average Feature Importances", plot=True, axis_title="Features"):
    x_pos = (np.arange(len(feature_names)))
    if plot:
        plt.figure(figsize=(12,6))
        plt.bar(x_pos, importances, align='center')
        plt.xticks(x_pos, feature_names, rotation=90)
        plt.xlabel(axis_title)
        plt.title(title)
