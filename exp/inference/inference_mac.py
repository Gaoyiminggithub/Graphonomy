import socket
import timeit
import numpy as np
from PIL import Image
from datetime import datetime
import os
import sys
from collections import OrderedDict
sys.path.append('./')

import torch
from torch.autograd import Variable
from torchvision import transforms
import cv2

from networks import deeplab_xception_transfer, graph
from dataloaders import custom_transforms as tr

import argparse
import torch.nn.functional as F

# ---------- Device selection: MPS → CPU ----------
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Metal (MPS)")
else:
    device = torch.device("cpu")
    print("Using CPU")

label_colours = [(0,0,0)
                , (128,0,0), (255,0,0), (0,85,0), (170,0,51), (255,85,0), (0,0,85), (0,119,221), (85,85,0), (0,85,85), (85,51,0), (52,86,128), (0,128,0)
                , (0,0,255), (51,170,221), (0,255,255), (85,255,170), (170,255,85), (255,255,0), (255,170,0)]

def flip(x, dim):
    indices = [slice(None)] * x.dim()
    indices[dim] = torch.arange(x.size(dim) - 1, -1, -1,
                                dtype=torch.long, device=x.device)
    return x[tuple(indices)]

def flip_cihp(tail_list):
    '''

    :param tail_list: tail_list size is 1 x n_class x h x w
    :return:
    '''
    # tail_list = tail_list[0]
    tail_list_rev = [None] * 20
    for xx in range(14):
        tail_list_rev[xx] = tail_list[xx].unsqueeze(0)
    tail_list_rev[14] = tail_list[15].unsqueeze(0)
    tail_list_rev[15] = tail_list[14].unsqueeze(0)
    tail_list_rev[16] = tail_list[17].unsqueeze(0)
    tail_list_rev[17] = tail_list[16].unsqueeze(0)
    tail_list_rev[18] = tail_list[19].unsqueeze(0)
    tail_list_rev[19] = tail_list[18].unsqueeze(0)
    return torch.cat(tail_list_rev,dim=0)

def decode_labels(mask, num_images=1, num_classes=20):
    """Decode batch of segmentation masks.

    Args:
      mask: result of inference after taking argmax.
      num_images: number of images to decode from the batch.
      num_classes: number of classes to predict (including background).

    Returns:
      A batch with num_images RGB images of the same size as the input.
    """
    n, h, w = mask.shape
    assert (n >= num_images), 'Batch size %d should be greater or equal than number of images to save %d.' % (
    n, num_images)
    outputs = np.zeros((num_images, h, w, 3), dtype=np.uint8)
    for i in range(num_images):
        img = Image.new('RGB', (len(mask[i, 0]), len(mask[i])))
        pixels = img.load()
        for j_, j in enumerate(mask[i, :, :]):
            for k_, k in enumerate(j):
                if k < num_classes:
                    pixels[k_, j_] = label_colours[k]
        outputs[i] = np.array(img)
    return outputs

def read_img(img_path):
    _img = Image.open(img_path).convert('RGB')  # return is RGB pic
    return _img

def img_transform(img, transform=None):
    sample = {'image': img, 'label': 0}

    sample = transform(sample)
    return sample

@torch.no_grad()
def inference(net, img_path='', output_path='./', output_name='f'):
    # ----- build adjacencies on correct device -----
    adj2_ = torch.from_numpy(graph.cihp2pascal_nlp_adj).float().to(device)
    adj2_test = adj2_.unsqueeze(0).unsqueeze(0).expand(1,1,7,20).transpose(2,3)

    adj1_ = torch.from_numpy(graph.preprocess_adj(graph.pascal_graph)).float().to(device)
    adj3_test = adj1_.unsqueeze(0).unsqueeze(0).expand(1,1,7,7)

    cihp_adj = graph.preprocess_adj(graph.cihp_graph)
    adj3_ = torch.from_numpy(cihp_adj).float().to(device)
    adj1_test = adj3_.unsqueeze(0).unsqueeze(0).expand(1,1,20,20)

    # ----- multi-scale -----
    scale_list = [1, 0.5, 0.75, 1.25, 1.5, 1.75]
    img = read_img(img_path)
    testloader_list, testloader_flip_list = [], []

    for pv in scale_list:
        composed = transforms.Compose([
            tr.Scale_only_img(pv),
            tr.Normalize_xception_tf_only_img(),
            tr.ToTensor_only_img()
        ])
        composed_flip = transforms.Compose([
            tr.Scale_only_img(pv),
            tr.HorizontalFlip_only_img(),
            tr.Normalize_xception_tf_only_img(),
            tr.ToTensor_only_img()
        ])
        testloader_list.append(img_transform(img, composed))
        testloader_flip_list.append(img_transform(img, composed_flip))

    start_time = timeit.default_timer()
    net.eval()
    outputs_final = None

    for iii, (sb, sb_flip) in enumerate(zip(testloader_list, testloader_flip_list)):
        inputs = sb['image'].unsqueeze(0).to(device)
        inputs_f = sb_flip['image'].unsqueeze(0).to(device)
        inputs = torch.cat((inputs, inputs_f), dim=0)

        if iii == 0:
            _, _, h, w = inputs.size()

        # forward
        outputs = net.forward(inputs, adj1_test, adj3_test, adj2_test)
        # TTA: average original + flipped-back
        outputs = (outputs[0] + flip(flip_cihp(outputs[1]), dim=-1)) / 2
        outputs = outputs.unsqueeze(0)

        if iii > 0:
            outputs = F.interpolate(outputs, size=(h, w), mode='bilinear', align_corners=True)
            outputs_final = outputs_final + outputs
        else:
            outputs_final = outputs.clone()

    predictions = torch.max(outputs_final, 1)[1]
    results = predictions.detach().cpu().numpy()
    vis_res = decode_labels(results)

    os.makedirs(output_path, exist_ok=True)
    Image.fromarray(vis_res[0]).save(os.path.join(output_path, f'{output_name}.png'))
    cv2.imwrite(os.path.join(output_path, f'{output_name}_gray.png'), results[0, :, :])

    print('time used for the multi-scale image inference:', timeit.default_timer() - start_time)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--loadmodel', default='', type=str)
    parser.add_argument('--img_path', default='', type=str)
    parser.add_argument('--output_path', default='', type=str)
    parser.add_argument('--output_name', default='', type=str)
    args = parser.parse_args()
 
    net = deeplab_xception_transfer.deeplab_xception_transfer_projection_savemem(
        n_classes=20, hidden_layers=128, source_classes=7
    )

    if args.loadmodel:
        state = torch.load(args.loadmodel, map_location=device)
        net.load_source_model(state)
        print('Loaded model:', args.loadmodel)
    else:
        raise RuntimeError('No model supplied via --loadmodel')

    net.to(device).eval()

    if not args.img_path:
        raise RuntimeError('Provide --img_path')
    if not args.output_path:
        args.output_path = './outputs'
    if not args.output_name:
        args.output_name = os.path.splitext(os.path.basename(args.img_path))[0]

    inference(net=net, img_path=args.img_path, output_path=args.output_path, output_name=args.output_name)
