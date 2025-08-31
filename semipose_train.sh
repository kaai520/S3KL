CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --master_port 65532 --nproc_per_node=8 pose_estimation/train.py --distributed \
    --cfg experiments/mix_mpii_ai/res18/256x256_PoseDual_pck@0.2_shuffle_block_one_stu_labellen100_dino_g2lcps.yaml
