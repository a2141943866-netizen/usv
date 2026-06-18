# start_train_50cm.py
from neupan import neupan

if __name__ == '__main__':
    # 读取你刚刚创建的 50cm 配置文件
    neupan_planner = neupan.init_from_yaml('dune_train_50cm.yaml')
    
    # 启动 DUNE 网络的训练
    print("开始训练 50cm 微型无人艇空间感知网络...")
    neupan_planner.train_dune()