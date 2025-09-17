import os
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import torch.optim as optim
import argparse
import pickle
import json
import matplotlib.pyplot as plt
from utils_bases import load_imagenet_1000, load_model
import torchvision.datasets as datasets
from torch.nn import functional as F

# 解析命令行参数
parser = argparse.ArgumentParser(description='FGSM 攻击，支持多代理模型或单个代理模型')
parser.add_argument('--victim', type=str, default='alexnet', help='目标模型')
parser.add_argument('--n_wb', type=int, default=20, help='多代理模型数量（仅在 attack_mode=weighted 时使用）')
parser.add_argument('--eps', type=float, default=0.3, help='扰动大小（L-infinity）')
parser.add_argument('--gpu', type=str, default='0', help='GPU ID')
parser.add_argument('--n_im', type=int, default=1000, help='攻击的图像数量')
parser.add_argument('--dataset_root', type=str, default='imagenet1000', help='ImageNet 数据集路径')
parser.add_argument('--weights_file', type=str, default='./weight_logs/', help='代理模型权重文件目录（仅在 attack_mode=weighted 时使用）')
parser.add_argument('--untargeted', action='store_true', help='非针对性攻击（默认针对性）')
parser.add_argument('--attack_mode', type=str, default='single', choices=['weighted', 'single'], help='攻击模式：weighted（多代理模型）或 single（单个代理模型）')
parser.add_argument('--single_model', type=str, default='resnet18', help='单个代理模型名称（仅在 attack_mode=single 时使用）')
args = parser.parse_args()

# 设置 GPU
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

# 定义图像预处理
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# def load_cifar10(dataset_root='cifar-10-batches-py', output_dir='cifar10_images'):
#     """
#     加载CIFAR-10数据集并转换为PNG图像文件
#     返回图像路径列表和对应的真实标签
#     """
#     # 创建输出目录
#     os.makedirs(output_dir, exist_ok=True)
#
#     # 检查是否已转换过
#     image_files = [f for f in os.listdir(output_dir) if f.endswith('.png')]
#     if len(image_files) == 10000:  # CIFAR-10测试集有10000张
#         print("使用缓存的CIFAR-10图像")
#         im_list = [os.path.join(output_dir, f) for f in sorted(image_files)]
#         with open(os.path.join(output_dir, 'labels.pkl'), 'rb') as f:
#             labels = pickle.load(f)
#         return im_list, labels
#
#     print("转换CIFAR-10为PNG图像...")
#     # 加载CIFAR-10测试集
#     test_data = datasets.CIFAR10(root=dataset_root, train=False, download=True)
#     images, labels = test_data.data, test_data.targets
#
#     im_list = []
#     # 保存为PNG文件
#     for i, (img, label) in enumerate(zip(images, labels)):
#         img_path = os.path.join(output_dir, f'image_{i:05d}.png')
#         Image.fromarray(img).save(img_path)
#         im_list.append(img_path)
#
#     # 保存标签
#     with open(os.path.join(output_dir, 'labels.pkl'), 'wb') as f:
#         pickle.dump(labels, f)
#
#     return im_list, labels
# 加载代理模型权重
def load_weights(weights_file):
    weights_file = weights_file + args.victim + '_' + str(args.n_wb) + '_weights_optimal_weights.json'
    try:
        with open(weights_file, 'r') as f:
            data = json.load(f)
        model_names = data['model_names']
        weights = np.array(data['optimal_weights'])
        if len(model_names) != len(weights):
            raise ValueError("权重文件中的模型数量与权重数量不匹配。")
        if not np.isclose(weights.sum(), 1.0, rtol=1e-5):
            print("警告：权重和不为 1，已归一化。")
            weights = weights / (weights.sum() + 1e-8)
        return model_names, weights
    except Exception as e:
        raise RuntimeError(f"加载权重文件 {weights_file} 失败：{str(e)}")

# FGSM 攻击
def fgsm_attack(image, target_label, wb_models, weights, eps, device, untargeted=False, attack_mode='weighted'):
    """
    使用加权多代理模型或单个代理模型生成 FGSM 对抗样本。
    """
    image = image.to(device)
    image.requires_grad = True
    loss_fn = nn.CrossEntropyLoss()

    if attack_mode == 'weighted':
        # 计算加权梯度
        weighted_grad = None
        for i, model in enumerate(wb_models):
            model.zero_grad()
            output = model(image)
            if untargeted:
                loss = loss_fn(output, target_label)
            else:
                loss = -loss_fn(output, target_label)  # 针对性攻击：最小化目标标签损失
            loss.backward()

            grad = image.grad.data
            if weighted_grad is None:
                weighted_grad = weights[i] * grad
            else:
                # print(weight[i],model)
                weighted_grad += weights[i] * grad

            image.grad.zero_()
    else:
        # 单个模型梯度
        model = wb_models[0]  # 仅使用第一个模型（单模型）
        model.zero_grad()
        output = model(image)
        if untargeted:
            loss = loss_fn(output, target_label)
        else:
            loss = -loss_fn(output, target_label)
        loss.backward()
        weighted_grad = image.grad.data

    # 生成扰动
    perturbation = eps * weighted_grad.sign()
    adv_image = image + perturbation
    adv_image = torch.clamp(adv_image, -2.0, 2.0)  # 归一化后图像范围

    return adv_image.detach()

# 评估攻击结果和干净样本识别
def evaluate_attack(model, image, adv_image, gt_label, tgt_label, device, untargeted=False):
    image = image.to(device)
    adv_image = adv_image.to(device)
    with torch.no_grad():
        orig_output = model(image)
        adv_output = model(adv_image)
        orig_pred = orig_output.argmax(dim=1).item()
        adv_pred = adv_output.argmax(dim=1).item()

    # 干净样本识别是否成功
    # print(orig_pred," : ", gt_label)
    clean_success = (orig_pred == gt_label)

    # 对抗攻击是否成功
    if untargeted:
        # print(1111)
        # print(adv_pred," : ",gt_label)
        adv_success = (adv_pred != gt_label)
    else:
        # print(2222)
        adv_success = (adv_pred == tgt_label)

    return orig_pred, adv_pred, clean_success, adv_success

def cw_attack(image, true_label, wb_models, weights, device, attack_mode='weighted',
                    alpha=0.01, epsilon=0.03, num_iter=40, C=0.0):
    """
    CW-like Logit Margin Attack（最大化 wrong_logit - correct_logit - C）
    参数：
        image: 输入图像 (1, C, H, W)
        true_label: 正确标签 (1,)
        wb_models: 模型列表
        weights: 模型权重
        device: 设备
        attack_mode: 'weighted' 或 'single'
        alpha: 步长
        epsilon: 最大扰动 (L_inf)
        num_iter: 迭代次数
        C: 安全间隔常数
    返回：
        adv_im: 对抗样本
    """
    image = image.clone().detach().to(device)
    X = image.clone()
    adv_im = image.clone()
    label = true_label.clone()
    num_classes = 1000

    label_mask = F.one_hot(label, num_classes=num_classes).float().to(device)

    for _ in range(num_iter):
        adv_im.requires_grad = True
        if attack_mode == 'weighted':
            out = 0
            for i, model in enumerate(wb_models):
                model.zero_grad()
                # print(model)
                logits = model(adv_im)
                out += weights[i] * logits
        else:
            out = wb_models[0](adv_im)

        correct_logit = torch.sum(label_mask * out)
        wrong_logit = torch.max((1 - label_mask) * out)
        loss = -(correct_logit - wrong_logit + C)

        grad = torch.autograd.grad(loss, adv_im, retain_graph=False, create_graph=False)[0]
        adv_im = adv_im.detach() + alpha * grad / torch.norm(grad, p=float('inf'))
        delta = torch.clamp(adv_im - X, min=-epsilon, max=epsilon)
        adv_im = (X + delta).detach()

    return adv_im.detach()

def logits_gap_attack(image, target_label, wb_models, weights, eps, device, alpha=1/255, steps=10, untargeted=False, attack_mode='weighted', C=0.0):
    """
    基于 logits 差值的攻击方法（CW-style），可兼容 weighted/single 模式。
    """
    image = image.clone().detach().to(device)
    ori_image = image.clone().detach()
    adv_image = image.clone().detach().requires_grad_(True)
    num_classes = wb_models[0](image)[1].shape[1] if isinstance(wb_models[0](image), tuple) else wb_models[0](image).shape[1]
    label_mask = F.one_hot(target_label, num_classes=num_classes).float().to(device)

    for step in range(steps):
        if attack_mode == 'weighted':
            logits = None
            for i, model in enumerate(wb_models):
                model.zero_grad()
                _, out = model(adv_image) if isinstance(model(adv_image), tuple) else (None, model(adv_image))
                if logits is None:
                    logits = weights[i] * out
                else:
                    logits += weights[i] * out
        else:
            model = wb_models[0]
            model.zero_grad()
            _, logits = model(adv_image) if isinstance(model(adv_image), tuple) else (None, model(adv_image))

        correct_logit = torch.sum(label_mask * logits)
        wrong_logit = torch.max((1 - label_mask) * logits)
        loss = -(correct_logit - wrong_logit + C)

        grad = torch.autograd.grad(loss, adv_image,
                                   retain_graph=False, create_graph=False)[0]

        adv_image = adv_image.detach() + alpha * grad / torch.norm(grad, float('inf'))
        delta = torch.clamp(adv_image - ori_image, min=-eps, max=eps)
        adv_image = (ori_image + delta).detach()
        adv_image.requires_grad = True

    return adv_image.detach()


def ifgsm_attack(image, target_label, wb_models, weights,device, eps=1,  alpha=1/255, steps=10, untargeted=False, attack_mode='weighted'):
    image = image.clone().detach().to(device)
    ori_image = image.clone().detach()
    loss_fn = nn.CrossEntropyLoss()

    adv_image = image.clone().detach().requires_grad_(True)

    for step in range(steps):
        if attack_mode == 'weighted':
            weighted_grad = None
            for i, model in enumerate(wb_models):
                model.zero_grad()
                output = model(adv_image)
                loss = loss_fn(output, target_label) if untargeted else -loss_fn(output, target_label)
                loss.backward(retain_graph=True)
                grad = adv_image.grad.data
                if weighted_grad is None:
                    weighted_grad = weights[i] * grad
                else:
                    weighted_grad += weights[i] * grad
                # adv_image.grad.zero_()
        else:
            model = wb_models[0]
            model.zero_grad()
            output = model(adv_image)
            loss = loss_fn(output, target_label) if untargeted else -loss_fn(output, target_label)
            loss.backward()
            weighted_grad = adv_image.grad.data

        adv_image = adv_image + alpha * weighted_grad.sign()
        eta = torch.clamp(adv_image - ori_image, min=-eps, max=eps)
        adv_image = torch.clamp(ori_image + eta, min=-2.0, max=2.0).detach_()
        adv_image.requires_grad = True

    return adv_image.detach()


# 主函数
def main():
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'

    # 加载代理模型
    if args.attack_mode == 'weighted':
        # 加载权重和多代理模型
        weights_model_names, weights = load_weights(args.weights_file)
        model_names = ['vgg16_bn', 'resnet18', 'squeezenet1_1', 'googlenet',
                       'mnasnet1_0', 'densenet161', 'efficientnet_b0',
                       'regnet_y_400mf', 'resnext101_32x8d', 'convnext_small',
                       'vgg13', 'resnet50', 'densenet201', 'inception_v3', 'shufflenet_v2_x1_0',
                       'mobilenet_v3_small', 'wide_resnet50_2', 'efficientnet_b4', 'regnet_x_400mf', 'vit_b_16'][:args.n_wb]
        if set(model_names) != set(weights_model_names):
            raise ValueError("权重文件中的模型名称与代码中的模型名称不匹配。")
        weights_ordered = np.zeros(len(model_names))
        for i, name in enumerate(model_names):
            idx = weights_model_names.index(name)
            weights_ordered[i] = weights[idx]
        wb_models = [load_model(name, device) for name in model_names]
    else:
        # 加载单个代理模型
        wb_models = [load_model(args.single_model, device)]
        weights_ordered = np.array([1.0])  # 单一模型权重为 1

    # 加载目标模型
    victim_model = load_model(args.victim, device)

    # 加载 ImageNet 数据
    im_list, gt_labels, tgt_labels = load_imagenet_1000(dataset_root=args.dataset_root)
    # 加载 CIFAR-10 数据
    # im_list, gt_labels = load_cifar10(dataset_root='cifar-10-batches-py')

    # tgt_labels = []
    # for i in range(len(im_list)):
    #     # 对于非目标攻击，目标标签不会被使用，但为了统一接口仍生成
    #     possible_targets = list(range(1000))
    #     possible_targets.remove(gt_labels[i] % 1000)  # 确保目标标签与真实标签不同
    #     tgt_labels.append(np.random.choice(possible_targets))
    #
    # # 只取指定数量的图像
    # if args.n_im > 0:
    #     im_list = im_list[:args.n_im]
    #     gt_labels = gt_labels[:args.n_im]
    #     tgt_labels = tgt_labels[:args.n_im]


    # 创建输出目录
    exp = f"{args.victim}_{args.n_wb}_eps{args.eps}_fgsm_{args.attack_mode}"
    if args.attack_mode == 'single':
        exp = f"{args.victim}_eps{args.eps}_fgsm_{args.single_model}"
    if args.untargeted:
        exp += '_untargeted'
    adv_root = './adv_images/' + args.victim
    log_root = './attack_logs'
    os.makedirs(adv_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)

    # 攻击统计
    clean_success_count = 0
    adv_success_count = 0
    total_images = min(args.n_im, len(im_list))

    # 攻击每张图像
    log_file = os.path.join(log_root, f'{exp}_results.txt')
    with open(log_file, 'w') as f:
        f.write("Image Index | Original Prediction | Adversarial Prediction | Clean Success | Adv Success\n")
    print("----------------------cw------------------")
    for im_idx in tqdm(range(total_images), desc="攻击图像"):
        img_path = im_list[im_idx]
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = preprocess(img).unsqueeze(0).to(device).cuda()   # (1, 3, 224, 224)
        except Exception as e:
            print(f"无法加载图像 {img_path}：{str(e)}")
            continue

        gt_label = torch.tensor([gt_labels[im_idx]], dtype=torch.long).to(device)
        tgt_label = torch.tensor([tgt_labels[im_idx]], dtype=torch.long).to(device)

        # 执行 FGSM 攻击
        adv_image = fgsm_attack(
            img_tensor,
            gt_label if args.untargeted else tgt_label,
            wb_models,
            weights_ordered,
            args.eps,
            device,
            untargeted=args.untargeted,
            attack_mode=args.attack_mode
        )

        # adv_image = ifgsm_attack(
        #     img_tensor,
        #     gt_label if args.untargeted else tgt_label,
        #     wb_models,
        #     weights_ordered,
        #     device=device,
        #     steps=10,
        #     untargeted=args.untargeted,
        #     attack_mode=args.attack_mode
        # )

        # adv_image = cw_attack(
        # img_tensor,
        #     gt_label,
        #     wb_models,
        #     weights_ordered,
        #     device=device,
        #     attack_mode=args.attack_mode,
        #     alpha=0.01,
        #     epsilon=args.eps,
        #     num_iter=40,
        #     C=0.0  # 可调整
        #     )

#         adv_image = logits_gap_attack(
#     img_tensor,
#     gt_label if args.untargeted else tgt_label,
#     wb_models,
#     weights_ordered,
#     eps=args.eps,
#     device=device,
#     alpha=args.eps ,
#     steps=40,
#     untargeted=args.untargeted,
#     attack_mode=args.attack_mode,
#     C=0.0  # 可调节的 margin 常数
# )


        # 评估攻击结果和干净样本识别
        orig_pred, adv_pred, clean_success, adv_success = evaluate_attack(
            victim_model,
            img_tensor,
            adv_image,
            gt_label.item(),
            tgt_label.item(),
            device,
            untargeted=args.untargeted
        )

        clean_success_count += int(clean_success)
        adv_success_count += int(adv_success)

        # 保存对抗图像
        adv_np = adv_image.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        # 反归一化以保存图像
        mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
        adv_np = (adv_np * std + mean) * 255
        adv_np = np.clip(adv_np, 0, 255).astype(np.uint8)
        plt.imsave(os.path.join(adv_root, f'{exp}_{im_idx}.png'), adv_np)

        # 记录结果
        with open(log_file, 'a') as f:
            f.write(f"{im_idx} | {orig_pred} | {adv_pred} | {clean_success} | {adv_success}\n")

    # 打印统计信息
    clean_success_rate = clean_success_count / total_images if total_images > 0 else 0
    adv_success_rate = adv_success_count / total_images if total_images > 0 else 0
    print(f"干净样本识别成功率: {clean_success_rate:.4f} ({clean_success_count}/{total_images})")
    print(f"对抗攻击成功率: {adv_success_rate:.4f} ({adv_success_count}/{total_images})")
    with open(log_file, 'a') as f:
        f.write(f"\n干净样本识别成功率: {clean_success_rate:.4f} ({clean_success_count}/{total_images})\n")
        f.write(f"对抗攻击成功率: {adv_success_rate:.4f} ({adv_success_count}/{total_images})\n")

if __name__ == '__main__':
    main()
