from metric import *
from params import *
from imports import *





def mask_to_rle(img):
    a=np.asarray(img)
    if a.ndim!=2 or not np.isin(a,[0,1]).all():
        raise ValueError('Expected a two-dimensional binary mask (0/1)')
    pixels=np.pad(a.ravel(order='F'),1)
    runs=np.flatnonzero(pixels[1:]!=pixels[:-1])+1
    runs[1::2]-=runs[::2]
    return ' '.join(map(str,runs))


def rle_to_mask(rle,shape):
    h,w=shape
    if h<=0 or w<=0:
        raise ValueError('Invalid shape')
    flat=np.zeros(h*w,dtype=np.uint8)
    if rle is None or str(rle).strip().lower() in ('','-1','nan'):
        return flat.reshape(shape,order='F')
    runs=list(map(int,str(rle).split()))
    if len(runs)%2:
        raise ValueError('Each start must have a length')
    last=0
    for start,length in zip(runs[::2],runs[1::2]):
        first=start-1
        end=first+length
        if first<last or length<1 or end>flat.size:
            raise ValueError('Overlapping, unsorted or out-of-range run')
        flat[first:end]=1
        last=end
    return flat.reshape(shape,order='F').copy()
def get_masks(img_name, mask_dic):
    return np.array([rle_to_mask(mask_dic[img_name][c], IMG_SHAPE)
                     for c in ['0', '1', '2', '3']]).transpose(1, 2, 0)


def plot_masks(img, masks):
    if masks.shape[0] == 5:
        masks = masks[1:, :, :]
    plt.figure(figsize=(15, 5))
    img = (img - img.min()) / (img.max() - img.min())
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    for i in range(4):
        if i < 3:
            img[masks[i] == 1, i] = 255
        else:
            img[masks[i] == 1, 0] = 200
            img[masks[i] == 1, 1] = 200

    faults = np.sum(np.sum(masks, axis=-1), axis=-1)
    plt.title(f'Pixel classes of sample : {faults}')

    plt.axis('off')
    plt.imshow(img)
    plt.show()

    
def viz_predictions(dataset, rles_pred, classes, n=1, plot_classes=[0, 1, 2, 3, 4]):
    count = 0
    while count < n:
        i = np.random.choice(len(dataset))
        if classes[i] in plot_classes:
            count += 1
            img, _, truth, _ = dataset[i]

            img = img[0]
            img = (img - img.min()) / (img.max() - img.min())
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            imgs = [img, np.copy(img)]

            pred = np.array([rle_to_mask(rle, IMG_SHAPE) for rle in rles_pred[4*i: 4*(i+1)]])
            assert truth.shape == pred.shape

            plt.figure(figsize=(15, 5))
            for k, masks in enumerate([truth, pred]):
                plt.subplot(2, 1, k+1)
                for i in range(4):
                    if i < 3:
                        imgs[k][masks[i] == 1, i] = 255
                    else:
                        imgs[k][masks[i] == 1, 0] = 200
                        imgs[k][masks[i] == 1, 1] = 200

                faults = np.sum(np.sum(masks, axis=-1), axis=-1)
                prefix = 'Pred' if k else 'Truth'
                plt.title(f'{prefix} - Pixel classes of sample : {faults}')
                plt.axis('off')
                plt.imshow(imgs[k])

            plt.show()
            dice = dice_np(np.array([pred]), np.array([truth]))
            print(f'Sample dice is {dice:.4f}')