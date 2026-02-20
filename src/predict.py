from timeit import default_timer as timer
import torch


def predict(model, img, transform, class_names):
    start_time = timer()
    img = transform(img).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        pred_logits = model(img)
        pred_probs = torch.softmax(pred_logits, dim=1)
    pred_labels_and_preds = {
        class_names[i]: float(pred_probs[0][i]) for i in range(len(class_names))
    }
    end_time = timer()
    pred_time = round(end_time - start_time, 4)
    return pred_labels_and_preds, pred_time
