def main():
    import torch.nn as nn
    from tqdm import tqdm
    import matplotlib.pyplot as plt
    import numpy as np
    import torch.nn.functional as F
    import os
    from dataset import SegamentationDataset
    from model import UNET

    # We use dataloader because it automatically create
    # ... shuffled batches from our datset efficiently for training
    from torch.utils.data import DataLoader

    import torch

    # This SegmentationDataset is imported from dataset file

    camvid_colors = np.array(
        [
            (128, 128, 128),
            (128, 0, 0),
            (192, 192, 128),
            (128, 64, 128),
            (0, 0, 192),
            (128, 128, 0),
            (192, 128, 128),
            (64, 64, 128),
            (64, 0, 128),
            (64, 64, 0),
            (0, 128, 192),
            (0, 0, 0),
        ],
        dtype=np.uint8,
    )

    # For saving predicted Images
    os.makedirs("Outputs", exist_ok=True)

    # SegamentationDataset() gives the path to the train_images and train_masks
    # What train_dataset does it get the numeric form of an image in the given index
    train_dataset = SegamentationDataset(
        "tain",
        "trainannot",
        augment=True,
    )

    # dataloader will pass some index value to train_dataset[0] and get the values
    # There contains 4 images of 3 channels for (RGB) and 4 images with 12 class for mask image
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    # if we want to see weather it works we can use next(iter(train_loader)) which give us the first batch with 4 images
    # images, masks = next(iter(train_loader))
    # print(images.shape)
    # print(masks.shape)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UNET().to(device)

    def compute_class_weights(dataset, num_classes=12, ignore_index=11):
        pixel_counts = torch.zeros(num_classes)
        for i in range(len(dataset)):
            _, mask = dataset[i]
            for cls in range(num_classes):
                if cls == ignore_index:
                    continue
                pixel_counts[cls] += (mask == cls).sum().item()

        pixel_counts = pixel_counts.clamp(min=1)
        total = pixel_counts.sum()
        freq = pixel_counts / total
        valid_freq = freq[freq > 0]
        median_freq = torch.median(valid_freq)
        weights = median_freq / freq
        weights[ignore_index] = 0.0
        weights = weights.clamp(max=5.0)

        return weights

    # Class ID	Object
    # 0	Sky
    # 1	Building
    # 2	Pole
    # 3	Road
    # 4	Pavement / Sidewalk
    # 5	Tree
    # 6	Traffic Sign
    # 7	Fence
    # 8	Car
    # 9	Pedestrian
    # 10    Bicyclist
    # 11	Road Marking
    class_weights = compute_class_weights(train_dataset).to(device)

    # This decide how wrong the model is
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=0.01, ignore_index=11
    )

    # Cross entroy and dice_weight importance
    ce_weight = 0.5
    dice_weight = 0.5

    # pred -> model raw output, target -> ground truth mask, smooth -> tiny number to avoid divion by zero
    # Dice loss is used in segmentation tasks to measure overlap between prediction and mask
    # Ouput = Generated ouput , targets = masked
    def dice_score(output, targets, smooth=1e-6):

        probs = torch.softmax(output, dim=1)

        targets_one_hot = F.one_hot(targets, num_classes=12)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        intersection = torch.sum(probs * targets_one_hot, dim=(0, 2, 3))
        union = torch.sum(probs, dim=(0, 2, 3)) + torch.sum(
            targets_one_hot, dim=(0, 2, 3)
        )

        dice = (2 * intersection + smooth) / (union + smooth)

        return dice[:11].mean()

    def iou_loss(output, targets, smooth=1e-6):
        probs = torch.softmax(output, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=12)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        intersection = torch.sum(probs * targets_one_hot, dim=(0, 2, 3))
        union = torch.sum(probs + targets_one_hot, dim=(0, 2, 3)) - intersection

        iou = (intersection + smooth) / (union + smooth)
        return iou[:11].mean()

    def visualize_prediction(model, fix, device, epoch):
        # put model in evaluation mode this -> Dropout gets turned off.
        model.eval()
        # Take one batch from validation
        images, masks = fix

        images = images.to(device)
        masks = masks.long().to(device)

        # This means don't calculate gradients.
        with torch.no_grad():
            # we predict the output
            outputs = model(images)
            # make the output into prob
            # we are using dim 1 is becuse in multi class sengmentation each channel give a prob
            # Each channel means if there are 12 channels and channel is in dim 1 that is dim 0= batch, dim 1= channel so
            preds = torch.argmax(outputs, dim=1)

        # Move to CPU for plotting
        # Permte is used to change the shape of the from 3, H, W to H, W, 3
        # Because matplotlib expects this format
        image = images[0].cpu().permute(1, 2, 0).numpy()
        image = (image - image.min()) / (image.max() - image.min())
        # removes extra dimenstion that is (1, H, W) to (H, W)
        mask = masks[0].cpu().squeeze()
        pred = preds[0].cpu().squeeze()

        mask_color = camvid_colors[mask.numpy()]
        pred_color = camvid_colors[pred.numpy()]

        # Plot
        # [Image, Groud truth | Prediction]
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))

        ax[0].imshow(image)
        ax[0].set_title("Image")
        ax[0].axis("off")

        ax[1].imshow(mask_color)
        ax[1].set_title("Ground Truth")
        ax[1].axis("off")

        ax[2].imshow(pred_color)
        ax[2].set_title("Prediction")
        ax[2].axis("off")

        save_path = f"Outputs/epoch_{epoch}.png"
        plt.savefig(save_path)
        plt.close()

    # Use the AdamW algorithm to update all model weight with
    # ... learning rate and apply small regualization
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=10, factor=0.5
    )

    start_epoch = 0
    best_dice = 0
    counter = 0

    if os.path.exists("/kaggle/working/checkpoint.pth"):

        checkpoint = torch.load("/kaggle/working/checkpoint.pth")
        model.load_state_dict(checkpoint["model_state"])

        start_epoch = checkpoint["epoch"] + 1
        best_dice = checkpoint["best_dice"]

        counter = 0
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])

        print(f"Resuming from epoch {start_epoch} with {optimizer.__class__.__name__}")

    # if os.path.exists("best_model.pth"):
    #     print("Loading best model...")

    #     model.load_state_dict(torch.load("best_model.pth"), strict=False)
    #     start_epoch = 70
    #     best_dice = 0.7182
    #     counter = 0

    #     optimizer = torch.optim.SGD(
    #         model.parameters(),
    #         lr=1e-4,
    #         momentum=0.9,
    #         weight_decay=1e-4,
    #         nesterov=True,
    #     )
    #     print("Model loaded successfully")
    #     print(f"Resuming epoch {start_epoch}")

    #     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #         optimizer, mode="max", patience=10, factor=0.5
    #     )
    #     ce_weight = 0.4
    #     dice_weight = 0.6
    # Passing the validation image and validation mask location to get the data

    val_dataset = SegamentationDataset(
        "val",
        "valannot",
        augment=False,
    )
    # This is used to create the DataLoader
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
    fix = next(iter(val_loader))

    # Hyperparameters for training set
    num_epochs = 200
    # patience is used for early stopper if the model is not learning it will stop the epoch
    patience = 15
    # best_dice is use t o save the best model

    visualize_prediction(model, fix, device, epoch="before_training")

    # Training starts
    for epoch in range(start_epoch, num_epochs):

        # This tells pytorch we are in training mode
        # randomly turns neurons off ( only in training) and updates running statistics
        model.train()

        # This store total loss for the epoch
        train_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}]")

        for images, masks in loop:

            images = images.to(device)
            masks = masks.long().to(device)

            # This gives us the predicted image
            outputs = model(images)

            # binary cross entopry loss since we are using binary values as output
            # CE focuses on pixel-level accuracy
            ce = criterion(outputs, masks)
            dice = dice_score(outputs, masks)
            dice_loss = 1 - dice

            loss = ce_weight * ce + dice_weight * dice_loss
            # we are resetting gradients before computing new ones.
            # If we dont reset them, they keep adding up from previous batches.
            optimizer.zero_grad()
            # This computes gradients which runs backpropagation.
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            # Update model weights. It uses gradients calculated in .backward()
            optimizer.step()
            # Update total loss in each iteration
            train_loss += loss.item()

            loop.set_postfix(loss=loss.item())

        # Average loss per batch
        train_loss /= len(train_loader)

        # Switch the model to evaluation mode
        model.eval()
        val_loss = 0
        dice_total = 0
        iou_total = 0

        # This tells python do not calculate the gradients
        with torch.no_grad():
            # This itrates through val_batches
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.long().to(device)

                # Predict the output
                outputs = model(images)

                # Calculate the binary cross entropy and dice score
                ce = criterion(outputs, masks)

                dice = dice_score(outputs, masks)
                iou = iou_loss(outputs, masks)

                dice_loss = 1 - dice
                loss = ce_weight * ce + dice_weight * dice_loss

                # update the val_loss and dice_total
                val_loss += loss.item()
                dice_total += dice.item()
                iou_total += iou.item()

                # To get the average dice score per batch

        val_dice = dice_total / len(val_loader)
        val_iou = iou_total / len(val_loader)
        # Average validation loss
        val_loss /= len(val_loader)
        scheduler.step(val_dice)
        current_lr = optimizer.param_groups[0]["lr"]
        optimizer_name = optimizer.__class__.__name__
        # This prints the information about the current epoch
        log_message = (
            f"Epoch {epoch+1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Val Loss={val_loss:.4f}, "
            f"Dice={val_dice:.4f}, "
            f"IoU={val_iou:.4f},  "
            f"LR= {current_lr:.6f}, "
            f"Optimizer= {optimizer_name} "
        )
        print(log_message)

        with open("training_log.txt", "a") as f:
            f.write(log_message + "\n")

        # To visualize the prediction we made
        # if epoch % 10 == 0:
        #     visualize_prediction(model, fix, device)

        # This is used to print the best model
        if val_dice > best_dice:
            best_dice = val_dice
            counter = 0
            torch.save(model.state_dict(), "best_model.pth")
            visualize_prediction(model, fix, device, epoch="best_model")

        else:
            counter += 1

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_dice": best_dice,
            "optimizer_name": optimizer.__class__.__name__,
        }

        torch.save(checkpoint, "checkpoint.pth")
        # Early stopper
        if epoch > 120 and counter >= patience:
            print("Early Stopping triggered.")
            break

    visualize_prediction(model, fix, device, epoch="final")


if __name__ == "__main__":
    main()
