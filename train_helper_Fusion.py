import os
import time
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
import numpy as np
from datetime import datetime
import torch.nn.functional as F
from datasets.crowd import Crowd_qnrf, Crowd_nwpu, Crowd_sh, CustomDataset
from Networks import FFNet_fusion as FFNet
from utils.pytorch_utils import Save_Handle, AverageMeter
import utils.log_utils as log_utils
from torch.utils.tensorboard import SummaryWriter
import wandb
from torch.utils.data import ConcatDataset
import tqdm

def train_collate(batch):
    transposed_batch = list(zip(*batch))
    images = torch.stack(transposed_batch[0], 0)
    points = transposed_batch[1]  # the number of points is not fixed, keep it as a list of tensor
    return images, points

class Trainer(object):
    def __init__(self, args):
        self.args = args
        self.isSegBaned = False
        self.tb_writer = None
    def setup(self):
        args = self.args
        sub_dir = (
            "{}-{}-{}-lr-{}-weightDecay-{}-jslWeight-{}-bs{}".format(
                args.run_name,
                args.dataset,
                args.crop_size,
                args.lr,
                # args.lr_mine,
                args.weight_decay,
                args.jsl_weight,
                args.batch_size,
                # args.mutual_weight
                # args.wot,
                # args.wtv,
                # args.reg,
                # args.num_of_iter_in_ot,
                # args.norm_cood,
            )
        )

        self.save_dir = os.path.join("ckpts".format(args.dataset), sub_dir)
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        time_str = datetime.strftime(datetime.now(), "%m%d-%H%M%S")
        self.logger = log_utils.get_logger(
            os.path.join(self.save_dir, "train-{:s}.log".format(time_str))
        )
        log_utils.print_config(vars(args), self.logger)

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.device_count = torch.cuda.device_count()
            assert self.device_count == 1
            self.logger.info("using {} gpus".format(self.device_count))
        else:
            raise Exception("gpu is not available")

        downsample_ratio = 8
        if args.dataset.lower() == "qnrf":
            self.datasets = {
                x: Crowd_qnrf(
                    os.path.join(
                        args.data_dir, x), args.crop_size, downsample_ratio, x
                )
                for x in ["train", "val"]
            }
        elif args.dataset.lower() == "nwpu":
            self.datasets = {
                x: Crowd_nwpu(
                    os.path.join(
                        args.data_dir, x), args.crop_size, downsample_ratio, x
                )
                for x in ["train", "val"]
            }
        elif args.dataset.lower() == "sha" or args.dataset.lower() == "shb":
            self.datasets = {
                "train": Crowd_sh(
                    os.path.join(args.data_dir, "train_data"),
                    args.crop_size,
                    downsample_ratio,
                    "train",
                ),
                "val": Crowd_sh(
                    os.path.join(args.data_dir, "test_data"),
                    args.crop_size,
                    downsample_ratio,
                    "val",
                ),
            }
        
        elif args.dataset.lower() == "custom":
            self.datasets = {
                "train": CustomDataset(
                    args.data_dir, args.crop_size, downsample_ratio, method="train"
                ),
                "val": CustomDataset(
                    args.data_dir, args.crop_size, downsample_ratio, method="valid"
                ),
            }
        else:
            raise NotImplementedError

        self.dataloaders = {
            x: DataLoader(
                self.datasets[x],
                collate_fn=(train_collate if x ==
                            "train" else default_collate),
                batch_size=(args.batch_size if x == "train" else 1),
                shuffle=(True if x == "train" else False),
                num_workers=args.num_workers * self.device_count,
                pin_memory=(True if x == "train" else False),
                drop_last=(True if args.dataset.lower() == "qnrf" and x == "train" else False),
            )
            for x in ["train", "val"]
        }

        self.model = FFNet.__dict__[args.arch](args)
        self.model.to(self.device)
        self.optimizer_main = optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


        self.start_epoch = 0

        # check if wandb has to log
        if args.wandb:
            self.wandb_run = wandb.init(
            config=args, project="FFNet", name=args.run_name
        )
        else : 
            wandb.init(mode="disabled")
    

        if args.resume:
            self.logger.info("loading pretrained model from " + args.resume)
            suf = args.resume.rsplit(".", 1)[-1]
            if suf == "tar":
                checkpoint = torch.load(args.resume, self.device)
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.optimizer_main.load_state_dict(
                    checkpoint["optimizer_main_state_dict"])
                self.start_epoch = checkpoint["epoch"] + 1
            elif suf == "pth":
                checkpoint = torch.load(args.resume, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    self.logger.info("Loaded model_state_dict from checkpoint.")
                else:
                    self.model.load_state_dict(checkpoint)
                    self.logger.info("Loaded raw state_dict.")
        else:
            self.logger.info("random initialization")

        self.mse = nn.MSELoss().to(self.device)
        self.mae = nn.SmoothL1Loss().to(self.device)
        self.save_list = Save_Handle(max_num=1)
        self.best_mae = np.inf
        self.best_mse = np.inf
        self.jsl_weight = args.jsl_weight
        self.tb_writer = SummaryWriter(log_dir=os.path.join(self.save_dir, 'tb_logs'))  # ✅ 添加


    def train(self):
        """training process"""
        args = self.args

        for epoch in range(self.start_epoch, args.max_epoch + 1):
            self.logger.info(
                "-" * 5 + "Epoch {}/{}".format(epoch, args.max_epoch) + "-" * 5
            )
            self.epoch = epoch
            self.train_epoch()
            if epoch % args.val_epoch == 0 and epoch >= args.val_start:
                self.val_epoch()

    def train_epoch(self):
        torch.autograd.set_detect_anomaly(True)
        epoch_count_loss = AverageMeter()
        epoch_loss = AverageMeter()
        epoch_mae = AverageMeter()
        epoch_mse = AverageMeter()
        epoch_js_loss = AverageMeter()
        epoch_mi_loss = AverageMeter()
        epoch_ssim_loss = AverageMeter()
        epoch_ssim_value = AverageMeter()
        epoch_start = time.time()
        self.model.train()  # Set model to training mode
        self.isSegBaned = False
        for step, (inputs, points) in enumerate(tqdm.tqdm(self.dataloaders["train"])):
            inputs = inputs.to(self.device)
            gd_count = np.array([len(p) for p in points], dtype=np.float32)
            N = inputs.size(0)

            with torch.set_grad_enabled(True):
                outputs , js_loss= self.model(inputs , self.isSegBaned)
                # B, C, H, W = low_feat_mine.shape
                outputs = outputs.to(self.device)

                count_loss = self.mae(
                    outputs.sum(1).sum(1).sum(1),
                    torch.from_numpy(gd_count).float().to(self.device),
                )
                
                epoch_count_loss.update(count_loss.item(), N)
                epoch_js_loss.update(js_loss.item(), N)
                

                
                loss_main = count_loss + js_loss * self.jsl_weight
                
                
                self.optimizer_main.zero_grad()
                loss_main.backward()
                self.optimizer_main.step()

               
                pred_count = (
                    torch.sum(outputs.view(N, -1),
                              dim=1).detach().cpu().numpy()
                )
                pred_err = pred_count - gd_count
                epoch_loss.update(loss_main.item(), N)
                epoch_mse.update(np.mean(pred_err * pred_err), N)
                epoch_mae.update(np.mean(abs(pred_err)), N)

                # log wandb
                wandb.log(
                    {
                        "train/TOTAL_loss": loss_main,
                        "train/count_loss": count_loss,
                        
                    
                        "train/pred_err": pred_err,
                    },
                    step=self.epoch,
                )

        self.logger.info(
            "Epoch {} Train, isSegBaned: {}, Loss: {:.2f}, Count Loss: {:.2f}, JSL : {:.2f}, MSE: {:.2f} MAE: {:.2f}, Cost {:.1f} sec".format(
                self.epoch,
                self.isSegBaned,
                epoch_loss.get_avg(),
                epoch_count_loss.get_avg(),
                epoch_js_loss.get_avg(),
               
                np.sqrt(epoch_mse.get_avg()),
                epoch_mae.get_avg(),
                time.time() - epoch_start,
            )
        )
        self.tb_writer.add_scalar("Train/Total_Loss", epoch_loss.get_avg(), self.epoch)
        self.tb_writer.add_scalar("Train/Count_Loss", epoch_count_loss.get_avg(), self.epoch)
        self.tb_writer.add_scalar("Train/JSD_Loss", epoch_js_loss.get_avg(), self.epoch)
        self.tb_writer.add_scalar("Train/MAE", epoch_mae.get_avg(), self.epoch)
        self.tb_writer.add_scalar("Train/MSE", epoch_mse.get_avg(), self.epoch)


        
        model_state_dic = self.model.state_dict()
        save_path = os.path.join(
            self.save_dir, "{}_ckpt.tar".format(self.epoch))
        torch.save(
            {
                "epoch": self.epoch,
                "optimizer_main_state_dict": self.optimizer_main.state_dict(),
                "model_state_dict": model_state_dic,
            },
            save_path,
        )
        self.save_list.append(save_path)

    def val_epoch(self):
        args = self.args
        self.isSegBaned = True
        epoch_start = time.time()
        self.model.eval()  # Set model to evaluate mode
        epoch_res = []
        for inputs, count, name in tqdm.tqdm(self.dataloaders["val"]):
            with torch.no_grad():
            
                inputs = inputs.to(self.device)
                crop_imgs, crop_masks = [], []
                b, c, h, w = inputs.size()
                rh, rw = args.crop_size, args.crop_size
                for i in range(0, h, rh):
                    gis, gie = max(min(h - rh, i), 0), min(h, i + rh)
                    for j in range(0, w, rw):
                        gjs, gje = max(min(w - rw, j), 0), min(w, j + rw)
                        crop_imgs.append(inputs[:, :, gis:gie, gjs:gje])
                        mask = torch.zeros([b, 1, h, w]).to(self.device)
                        mask[:, :, gis:gie, gjs:gje].fill_(1.0)
                        crop_masks.append(mask)
                crop_imgs, crop_masks = map(
                    lambda x: torch.cat(x, dim=0), (crop_imgs, crop_masks)
                )

                crop_preds = []
                nz, bz = crop_imgs.size(0), args.batch_size
                for i in range(0, nz, bz):
                    gs, gt = i, min(nz, i + bz)
                    crop_pred , _= self.model(crop_imgs[gs:gt] , self.isSegBaned)

                    _, _, h1, w1 = crop_pred.size()
                    crop_pred = (
                        F.interpolate(
                            crop_pred,
                            size=(h1 * 8, w1 * 8),
                            mode="bilinear",
                            align_corners=True,
                        )
                        / 64
                    )

                    crop_preds.append(crop_pred)
                crop_preds = torch.cat(crop_preds, dim=0)

                # splice them to the original size
                idx = 0
                pred_map = torch.zeros([b, 1, h, w]).to(self.device)
                for i in range(0, h, rh):
                    gis, gie = max(min(h - rh, i), 0), min(h, i + rh)
                    for j in range(0, w, rw):
                        gjs, gje = max(min(w - rw, j), 0), min(w, j + rw)
                        # print(pred_map[:, :, gis:gie, gjs:gje].shape)
                        # print(crop_preds[idx].shape)
                        pred_map[:, :, gis:gie, gjs:gje] += crop_preds[idx]
                        idx += 1
                # for the overlapping area, compute average value
                # print(pred_map.shape)
                mask = crop_masks.sum(dim=0).unsqueeze(0)
                outputs = pred_map / mask

                res = count[0].item() - torch.sum(outputs).item()
                epoch_res.append(res)
        epoch_res = np.array(epoch_res)
        mse = np.sqrt(np.mean(np.square(epoch_res)))
        mae = np.mean(np.abs(epoch_res))

        self.logger.info(
            "Epoch {} Val, isSegBaned: {}, MSE: {:.2f} MAE: {:.2f}, Cost {:.1f} sec".format(
                self.epoch,self.isSegBaned, mse, mae, time.time() - epoch_start
            )
        )

        # log wandb
        wandb.log({"val/MSE": mse, "val/MAE": mae}, step=self.epoch)
        self.tb_writer.add_scalar("Val/MAE", mae, self.epoch)
        self.tb_writer.add_scalar("Val/MSE", mse, self.epoch)
        model_state_dic = self.model.state_dict()
        print("Comaprison", mae,  self.best_mae)
        if mae < self.best_mae:
            self.best_mae = mae
            self.logger.info(
                "save best MAE model: mae {:.2f}, mse {:.2f}, epoch {}".format(mae, mse, self.epoch)
            )
            model_path = os.path.join(self.save_dir, "best_model_mae.pth")
            torch.save({
                'epoch': self.epoch,
                'mae': mae,
                'mse': mse,
                'model_state_dict': model_state_dic,

            }, model_path)

            if args.wandb:
                artifact = wandb.Artifact("model_best_mae", type="model")
                artifact.add_file(model_path)
                self.wandb_run.log_artifact(artifact)

        if mse < self.best_mse:
            self.best_mse = mse
            self.logger.info(
                "save best MSE model: mse {:.2f}, mae {:.2f}, epoch {}".format(mse, mae, self.epoch)
            )
            model_path = os.path.join(self.save_dir, "best_model_mse.pth")
            torch.save({
                'epoch': self.epoch,
                'mae': mae,
                'mse': mse,
                'model_state_dict': model_state_dic,
               
            }, model_path)


            if args.wandb:
                artifact = wandb.Artifact("model_best_mse", type="model")
                artifact.add_file(model_path)
                self.wandb_run.log_artifact(artifact)
            
            




