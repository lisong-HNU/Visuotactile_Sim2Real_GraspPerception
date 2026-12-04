
import argparse
from common import load_config
from train import train_net

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='config.yaml')
    parser.add_argument('--variant',choices=['proposed','wo_mg','df','visual','tactile','patch_only','patch_sa','patch_ta'])
    args=parser.parse_args(); cfg=load_config(args.config)
    if args.variant: cfg['model']['variant']=args.variant
    train_net(cfg)
