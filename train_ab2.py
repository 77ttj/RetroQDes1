from argparse import ArgumentParser

import torch
import sklearn
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from utils_ab import *
from chemprop.models.model import MoleculeModel
from torch.optim import Adam, lr_scheduler
from dgllife.utils import EarlyStopping
from get_edit import *

def get_accuracy(a_preds,b_preds,alabs,blabs,bg):

    nodes_sep = bg[0].a_scope
    edges_sep = bg[0].b_scope

    st = 0
    et=0
    num_acc = 0
    for i in range(len(nodes_sep)):

        a_mol = a_preds[st:st+nodes_sep[i][1], :]
        b_mol = b_preds[et:et+edges_sep[i][1], :]
        edit_id_a, edit_proba_a = output2edit(a_mol, 1)
        edit_id_b, edit_proba_b = output2edit(b_mol, 1)
        if edit_proba_a==[] or edit_proba_b==[]:
            num_acc += 1
            continue
        if edit_proba_a[0] > edit_proba_b[0]:
            site = edit_id_a[0][0]
            temp = edit_id_a[0][1]
            if alabs[st:st+nodes_sep[i][1]][site].item() == temp:
                num_acc += 1
        else:
            site = edit_id_b[0][0]
            temp = edit_id_b[0][1]
            if blabs[et:et+edges_sep[i][1]][site].item() == temp:
                num_acc += 1

        st+=nodes_sep[i][1]
        et+=edges_sep[i][1]
    return num_acc


def run_a_train_epoch(args, writer, epoch, model, data_loader, loss_criterion, optimizer):
    model.train()
    train_loss = 0
    train_acc = 0
    for batch_id, batch_data in enumerate(data_loader):
        smiles, bg,  batch_adj,batch_dis,batch_clb,qms,atom_labels, bond_labels, BE_matrix, masks = batch_data
        if len(smiles) == 1:
            continue

        atom_labels, bond_labels, BE_matrix = atom_labels.to(args.device), bond_labels.to(args.device), [torch.tensor(t, dtype=torch.float32).to(args.device) for t in BE_matrix]
        batch_adj = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_adj]
        batch_dis = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_dis]
        batch_clb = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_clb]
        if args.BE_matrix:
            atom_logits, bond_logits = model(bg, qms,batch_adj, batch_dis, batch_clb)
        else:
            atom_logits, bond_logits = model(bg, qms)

        loss_a = loss_criterion(atom_logits, atom_labels)
        loss_b = loss_criterion(bond_logits, bond_labels)
        # a_mask = torch.tensor(masks[0], dtype=torch.float32).to(args.device)
        # b_mask = torch.tensor(masks[1], dtype=torch.float32).to(args.device)
        total_loss = torch.cat([loss_a, loss_b]).mean()
        train_loss += total_loss.item()

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), args.max_clip)
        optimizer.step()

        if batch_id % args.print_every == 0:
            print('\repoch %d/%d, batch %d/%d, loss %.4f' % (
            epoch + 1, args.num_epochs, batch_id + 1, len(data_loader), total_loss), end='', flush=True)
    writer.add_scalar("train loss/epochs", train_loss / batch_id, epoch + 1)
    print('\nepoch %d/%d, training loss: %.4f' % (epoch + 1, args.num_epochs, train_loss / batch_id))


def run_an_eval_epoch(args, epoch,model, data_loader, loss_criterion):
    model.eval()
    val_loss = 0
    val_acc = 0
    val_accuracy=0
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            smiles, bg,  batch_adj,batch_dis,batch_clb,qms,atom_labels, bond_labels, BE_matrix, masks = batch_data
            atom_labels, bond_labels, BE_matrix = atom_labels.to(args.device), bond_labels.to(args.device), [torch.tensor(t, dtype=torch.float32).to(args.device) for t in BE_matrix]
            batch_adj = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_adj]
            batch_dis = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_dis]
            batch_clb = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_clb]
            if args.BE_matrix:
                atom_logits, bond_logits = model(bg, qms,batch_adj, batch_dis, batch_clb)
            else:
                atom_logits, bond_logits,  = model(bg, qms)

            loss_a = loss_criterion(atom_logits, atom_labels)
            loss_b = loss_criterion(bond_logits, bond_labels)
            total_loss = torch.cat([loss_a, loss_b]).mean()
            val_loss += total_loss.item()
            a_preds = nn.Softmax(dim=1)(atom_logits)
            b_preds = nn.Softmax(dim=1)(bond_logits)
            if (epoch + 1) % 10 == 0:
                val_acc += get_accuracy(a_preds, b_preds, atom_labels.cpu(), bond_labels.cpu(), bg)

            elif (epoch+1)%10==9:
                val_acc += get_accuracy(a_preds, b_preds, atom_labels.cpu(), bond_labels.cpu(), bg)
    val_accuracy = val_acc / ((batch_id + 1) * args.batch_size)
    print('val auc:', val_accuracy)

    return val_loss / batch_id,val_accuracy


def main(args):
    args.model_dir = './models/USPTO50K_molqm_fastbatt_20260611_900_/'
    mkdir_p(args.model_dir)
    if args.use_class:
        args.model_path = args.model_dir + 'Retro_class_model.pth'
    else:
        args.model_path = args.model_dir + 'Retro_model.pth'
    args.config_path = './data/configs/%s' % args.config
    args.data_dir = './data/%s' % args.dataset

    args = get_configure(args)
    model= MoleculeModel(args)
    model.to(args.device)
    loss_criterion1 = nn.CrossEntropyLoss(reduction='none')
    optimizer = Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    #   scheduler = lr_scheduler.StepLR(optimizer, step_size=args['schedule_step'])
    scheduler = lr_scheduler.CosineAnnealingWarmRestarts(optimizer, args.schedule_step, verbose=True)
    stopper = EarlyStopping(mode='lower', patience=args.patience, filename=args.model_path)
    # breakpoint()
    train_loader, val_loader, test_loader = load_dataloader2(args)
    writer = SummaryWriter(log_dir="./checkpoints/tensorboards_260511")
    #args.num_epochs
    epochs = args.num_epochs
    if args.train_on_path:
        epochs = args.num_epochs+50
        print('Start training_on_path...')
        model_name = 'RetroModel_70.pth'
        start_epoch = int(model_name.split('.')[0].split('_')[-1])
        args.model_path = './models/USPTO50K_molqm_fastbatt_Aatt_BE20260611_900_matrixs_/%s' % model_name
        if os.path.exists(args.model_path):
            if 'cycle' in model_name:
                checkpoint = torch.load(args.model_path, map_location=args.device)
                model_state_dict = checkpoint['model_state_dict']  # 使用cycle模型
                model.load_state_dict(model_state_dict)
            else:
                checkpoint = torch.load(args.model_path, map_location=args.device)
                model.load_state_dict(checkpoint)
            for epoch in range(start_epoch, epochs):
                run_a_train_epoch(args, writer, epoch, model, train_loader, loss_criterion1, optimizer)
                val_loss, val_acc = run_an_eval_epoch(args, epoch, model, val_loader, loss_criterion1)
                writer.add_scalar("val loss/epochs", val_loss, epoch + 1)
                writer.add_scalar("val accuracy/epochs", val_acc, epoch + 1)
                path = args.model_dir + 'RetroModel_%s.pth' % (epoch + 1)
                if (epoch + 1) >= 25:
                    torch.save(model.state_dict(), path)
                print('epoch %d/%d, validation loss: %.4f' % (epoch + 1, args.num_epochs, val_loss))
                stopper.filename = args.model_path.replace('.pth', '_cycle%d.pth' % ((epoch // args.schedule_step) + 1))
                early_stop = stopper.step(1 / (epoch + 1), model)  # no early stop
                scheduler.step()

            stopper.load_checkpoint(model)
            test_loss, test_acc = run_an_eval_epoch(args, epochs, model, val_loader, loss_criterion1)
            print('test loss: %.4f' % test_loss)
            average_models(args)
            return
        else:
            print('model path is not exits!')
            return
    else:
        for epoch in range(0, epochs):
            run_a_train_epoch(args, writer, epoch, model, train_loader, loss_criterion1, optimizer)
            val_loss,val_acc = run_an_eval_epoch(args, epoch,model, val_loader, loss_criterion1)
            writer.add_scalar("val loss/epochs", val_loss, epoch + 1)
            writer.add_scalar("val accuracy/epochs", val_acc, epoch + 1)
            path = args.model_dir + 'RetroModel_%s.pth' % (epoch + 1)
            if (epoch + 1) >= 25:
                torch.save(model.state_dict(), path)
            print('epoch %d/%d, validation loss: %.4f' % (epoch + 1, args.num_epochs, val_loss))
            stopper.filename = args.model_path.replace('.pth', '_cycle%d.pth' % ((epoch // args.schedule_step) + 1))
            early_stop = stopper.step(1 / (epoch + 1), model)  # no early stop
            scheduler.step()

        stopper.load_checkpoint(model)
        test_loss,test_acc = run_an_eval_epoch(args, epochs, model,val_loader, loss_criterion1)
        print('test loss: %.4f' % test_loss)
        average_models(args)
        return


if __name__ == '__main__':
    parser = ArgumentParser('LocalRetro training arguements')
    parser.add_argument('-g', '--gpu', default='cuda:1', help='GPU device to use')
    parser.add_argument('--BE_matrix', default=True, help='BE matrix to use')
    parser.add_argument('-d', '--dataset', default='USPTO_50K', help='Dataset to use')
    parser.add_argument('-c', '--config', default='default_config.json', help='Configuration of model')
    parser.add_argument('-b', '--batch-size', type=int, default=32, help='Batch size of dataloader')
    parser.add_argument('-n', '--num-epochs', type=int, default=70, help='Maximum number of epochs for training')
    parser.add_argument('-p', '--patience', type=int, default=5, help='Patience for early stopping')
    parser.add_argument('-cl', '--max-clip', type=int, default=20, help='Maximum number of gradient clip')
    parser.add_argument('-lr', '--learning-rate', type=float, default=0.0002, help='Learning rate of optimizer')
    parser.add_argument('-l2', '--weight-decay', type=float, default=1e-7, help='Weight decay of optimizer')
    parser.add_argument('-ss', '--schedule_step', type=int, default=10, help='Step size of learning scheduler')
    parser.add_argument('-nw', '--num-workers', type=int, default=2, help='Number of processes for data loading')
    parser.add_argument('-pe', '--print-every', type=int, default=20,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--train_on_path', type=bool, default=False, help='if train on path or not')
    parser.add_argument('--use_class', type=bool, default=False, help='if use class')
    parser.add_argument('--hidden_size', type=int, default=900, help='hidden size')
    parser.add_argument('--node_out_feats', type=int, default=600, help='Print the training progress every X mini-batches')
    parser.add_argument('--num_heads', type=int, default=6, help='Print the training progress every X mini-batches')
    parser.add_argument('--activation',default='ReLU')
    parser.add_argument('--depth', type=int, default=6,help='Print the training progress every X mini-batches')
    parser.add_argument('--bias',type=bool,default=False)
    parser.add_argument('--dropout',type=float,default=0.10)
    parser.add_argument('--featurizer', type=bool, default=False, help='Print the training progress every X mini-batches')
    parser.add_argument('--atom_attention',type=bool,default=False)
    parser.add_argument('--bond_attention', type=bool, default=False)
    parser.add_argument('--bond_fast_attention', type=bool, default=True)
    parser.add_argument('--no_features_scaling',type=bool,default=True)
    parser.add_argument('--f_scale', type=float, default=0.2,help='The scale of matrices added the attention weight')
    parser.add_argument('--overwrite_default_atom_features',type=bool,default=False)
    parser.add_argument('--overwrite_default_bond_features', type=bool, default=False)
    parser.add_argument('--use_input_features',type=bool,default=True)
    parser.add_argument('--number_of_molecules',type=int,default=1)
    parser.add_argument('--mpn_shared',type=bool,default=False)
    parser.add_argument('--atom_messages', type=bool, default=False)
    parser.add_argument('--undirected', type=bool, default=False)
    parser.add_argument('--distance', type=bool, default=True)
    parser.add_argument('--adjacency', type=bool, default=True)
    parser.add_argument('--coulomb', type=bool, default=True)
    parser.add_argument('--normalize_matrices', type=bool, default=True)

    args = parser.parse_args()
    # args.model_dir = './models/USPTO50K_molqm_batt_Aatt_BE20260323_600_matrixs/'
    # average_models(args)
    args.mode = 'train'
    args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')
    print('Using device %s' % args.device)
    main(args)
