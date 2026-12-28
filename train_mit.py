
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
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
import os
import datetime
import torch.nn.functional as F
# from datetime import datetime
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
# os.environ['MASTER_ADDR'] = 'localhost'
#
# os.environ['MASTER_PORT'] = '6789'
def get_accuracy(a_preds,b_preds,alabs,blabs,bg):
    # nodes_sep=[]
    # edges_sep=[]
    # for mol in bg[0]:
    #     nodes_sep.append(mol.GetNumAtoms())
    #     edges_sep.append(mol.GetNumBonds()*2)
    nodes_sep = bg[0].a_scope
    edges_sep = bg[0].b_scope


    st = 0
    et=0
    num_acc = 0
    for i in range(len(nodes_sep)):

        a_mol = a_preds[st:st+nodes_sep[i][1], :]
        b_mol = b_preds[et:et+edges_sep[i][1], :]
        edit_id_a, edit_proba_a = output2edit_mit(a_mol, 1)
        edit_id_b, edit_proba_b = output2edit_mit(b_mol, 1)
        if edit_proba_a==[] or edit_proba_b==[]:
            num_acc += 1
            continue
        if edit_proba_a[0] > edit_proba_b[0]:
            site = edit_id_a[0][0]
            temp = edit_id_a[0][1]
            if alabs[st:st+nodes_sep[i][1]][site] == temp:
                num_acc += 1
        else:
            site = edit_id_b[0][0]
            temp = edit_id_b[0][1]
            if blabs[et:et+edges_sep[i][1]][site] == temp:
                num_acc += 1

        st+=nodes_sep[i][1]
        et+=edges_sep[i][1]
    return num_acc


def run_a_train_epoch(args, writer, epoch, model, data_loader, loss_criterion, optimizer):
    model.train()
    train_loss = 0
    train_acc = 0
    for batch_id, batch_data in enumerate(data_loader):
        smiles, bg,  batch_adj,batch_dis,batch_clb,qms,atom_labels, bond_labels, BE_matrixs, masks = batch_data
        if len(smiles) == 1:
            continue

        atom_labels, bond_labels = atom_labels.to(args.device), bond_labels.to(args.device)
        atom_logits, bond_logits = model(bg, qms,batch_adj,batch_dis,batch_clb)

        loss_a = loss_criterion(atom_logits, atom_labels)

        # loss_nodeclassfication = -ce_loss
        # pt1 = torch.exp(-F.cross_entropy(atom_logits, atom_labels))
        # loss_node = -((1 - pt1) **0.5) * 0.9 * loss_a

        loss_b = loss_criterion(bond_logits, bond_labels)
        # pt2 = torch.exp(-F.cross_entropy(bond_logits, bond_labels))
        # loss_bond = -((1 - pt2) ** 0.5) * 0.9 * loss_b

        total_loss = torch.cat([loss_a, loss_b]).mean()
        train_loss += total_loss.item()

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), args.max_clip)
        optimizer.step()

        if batch_id % args.print_every == 0:
            print('\repoch %d/%d, batch %d/%d, loss %.4f' % (
            epoch + 1, args.num_epochs, batch_id + 1, len(data_loader), total_loss), end='', flush=True)

    if torch.distributed.get_rank() == 0:
        writer.add_scalar("train loss/epochs", train_loss / batch_id, epoch + 1)
        print('\nepoch %d/%d, training loss: %.4f' % (epoch + 1, args.num_epochs, train_loss / batch_id))


def run_an_eval_epoch(args, epoch,model, data_loader, loss_criterion):
    model.eval()
    val_loss = 0
    val_acc = 0
    val_accuracy=0
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            smiles, bg,  batch_adj,batch_dis,batch_clb,qms,atom_labels, bond_labels, BE_matrixs, masks = batch_data
            atom_labels, bond_labels = atom_labels.to(args.device), bond_labels.to(args.device)
            atom_logits, bond_logits = model(bg, qms,batch_adj,batch_dis,batch_clb)

            loss_a = loss_criterion(atom_logits, atom_labels)
            loss_b = loss_criterion(bond_logits, bond_labels)
            total_loss = torch.cat([loss_a, loss_b]).mean()
            val_loss += total_loss.item()
            a_preds = nn.Softmax(dim=1)(atom_logits)
            b_preds = nn.Softmax(dim=1)(bond_logits)
            if (epoch+1)%20==0:

                val_acc += get_accuracy(a_preds.cpu().numpy(), b_preds.cpu().numpy(), atom_labels.cpu().numpy(), bond_labels.cpu().numpy(), bg)

    val_accuracy = val_acc / ((batch_id + 1) * args.batch_size)
    if torch.distributed.get_rank() == 0:
        print('test auc:', val_accuracy)

    return val_loss / batch_id,val_accuracy


def main(args):
    args.model_dir = './models/USPTOMIT_molqm_batt260521/'
    mkdir_p(args.model_dir)
    args.model_path = args.model_dir + 'Retro_model_MIT.pth'
    args.config_path = './data/configs/%s' % args.config
    args.data_dir = './data/%s' % args.dataset

    args = get_configure(args)
    print(torch.cuda.device_count())
    if args.local_rank!=-1:
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group(backend='gloo',timeout=datetime.timedelta(seconds=100000))

    world_size = dist.get_world_size()
    train_loader, val_loader, test_loader = load_dataloader_mit(args)
    model= MoleculeModel(args)
    model.to(args.device)
    print(f"/n Number of parameters: {param_count(model)}")
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank],
                                                      output_device=args.local_rank,find_unused_parameters=True)
    print('ddp jieshu')
    loss_criterion = nn.CrossEntropyLoss(reduction='none')
    optimizer = Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    #   scheduler = lr_scheduler.StepLR(optimizer, step_size=args['schedule_step'])
    scheduler = lr_scheduler.CosineAnnealingWarmRestarts(optimizer, args.schedule_step, verbose=True)
    stopper = EarlyStopping(mode='lower', patience=args.patience, filename=args.model_path)


    writer = SummaryWriter(log_dir="./checkpoints/tensorboards")
    for epoch in range(args.num_epochs):
        run_a_train_epoch(args, writer, epoch, model, train_loader, loss_criterion, optimizer)
        val_loss,val_acc = run_an_eval_epoch(args, epoch,model, test_loader, loss_criterion)

        path = './models/USPTOMIT_molqm_batt260521/RetroModel_%s.pth' % (epoch + 1)
        stopper.filename = args.model_path.replace('.pth', '_cycle%d.pth' % ((epoch // args.schedule_step) + 1))
        if torch.distributed.get_rank()==0:
            writer.add_scalar("val loss/epochs", val_loss, epoch + 1)
            writer.add_scalar("val accuracy/epochs", val_acc, epoch + 1)

            if (epoch + 1) >= 28:
                torch.save({'epoch':epoch,'model_state_dict':model.module.state_dict(),
                            'optimizer_state_dict':optimizer.state_dict(),
                            },path)
                # torch.save(model.module.state_dict(), path)
            print('epoch %d/%d, validation loss: %.4f' % (epoch + 1, args.num_epochs, val_loss))

            early_stop = stopper.step(1 / (epoch + 1), model)  # no early stop
        scheduler.step()
    dist.barrier()
    dist.destroy_process_group()
    stopper.load_checkpoint(model)
    test_loss,test_acc = run_an_eval_epoch(args,epoch ,model, val_loader, loss_criterion)
    print('test loss: %.4f' % test_loss)
    average_models(args)
    return


if __name__ == '__main__':
    parser = ArgumentParser('LocalRetro training arguements')
    parser.add_argument('-g', '--gpu', default='cuda:3', help='GPU device to use')
    parser.add_argument('-d', '--dataset', default='USPTO_MIT', help='Dataset to use')
    parser.add_argument('--BE_matrix', default=True, help='BE matrix to use')
    parser.add_argument('-c', '--config', default='default_config.json', help='Configuration of model')
    parser.add_argument('-b', '--batch-size', type=int, default=32, help='Batch size of dataloader')
    parser.add_argument('-n', '--num-epochs', type=int, default=100, help='Maximum number of epochs for training')
    parser.add_argument('-p', '--patience', type=int, default=5, help='Patience for early stopping')
    parser.add_argument('-cl', '--max-clip', type=int, default=80, help='Maximum number of gradient clip')
    parser.add_argument('-lr', '--learning-rate', type=float, default=1e-4, help='Learning rate of optimizer')
    parser.add_argument('-l2', '--weight-decay', type=float, default=1e-6, help='Weight decay of optimizer')
    parser.add_argument('-ss', '--schedule_step', type=int, default=10, help='Step size of learning scheduler')
    parser.add_argument('-nw', '--num-workers', type=int, default=1, help='Number of processes for data loading')
    parser.add_argument('-pe', '--print-every', type=int, default=20,
                        help='Print the training progress every X mini-batches')
    parser.add_argument("--local_rank", default=os.getenv('LOCAL_RANK', -1), type=int)
    parser.add_argument('--use_class', type=bool, default=False, help='Print the training progress every X mini-batches')
    parser.add_argument('--hidden_size', type=int, default=900, help='Print the training progress every X mini-batches')
    parser.add_argument('--node_out_feats', type=int, default=600, help='Print the training progress every X mini-batches')
    parser.add_argument('--num_heads', type=int, default=6, help='Print the training progress every X mini-batches')
    parser.add_argument('--activation',default='ReLU')
    parser.add_argument('--depth', type=int, default=6,help='Print the training progress every X mini-batches')
    parser.add_argument('--bias',type=bool,default=False)
    parser.add_argument('--dropout',type=float,default=0.15)
    parser.add_argument('--featurizer', type=bool, default=False, help='Print the training progress every X mini-batches')
    parser.add_argument('--atom_attention',type=bool,default=False)
    parser.add_argument('--bond_attention', type=bool, default=True)
    parser.add_argument('--bond_fast_attention', type=bool, default=False)
    parser.add_argument('--no_features_scaling',type=bool,default=True)
    parser.add_argument('--f_scale', type=float, default=0.45,help='The scale of matrices added the attention weight')
    parser.add_argument('--overwrite_default_atom_features',type=bool,default=False)
    parser.add_argument('--overwrite_default_bond_features', type=bool, default=False)
    parser.add_argument('--use_input_features',type=bool,default=True)
    parser.add_argument('--number_of_molecules',type=int,default=1)
    parser.add_argument('--mpn_shared',type=bool,default=False)
    parser.add_argument('--atom_messages', type=bool, default=False)
    parser.add_argument('--undirected', type=bool, default=False)
    parser.add_argument('--distance', type=bool, default=False)
    parser.add_argument('--adjacency', type=bool, default=False)
    parser.add_argument('--coulomb', type=bool, default=False)
    parser.add_argument('--normalize_matrices', type=bool, default=True)

    args = parser.parse_args()
    args.mode = 'train'
    args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')
    print('Using device %s' % args.device)
    main(args)
#      nohup python -m torch.distributed.launch --nproc_per_node=2 train_mit.py > output.log 2>&1 &
