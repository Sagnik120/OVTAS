import numpy as np

def get_labels_start_end_time(frame_wise_labels, bg_class=["background"]):
    labels = []
    starts = []
    ends = []
    last_label = frame_wise_labels[0]
    if frame_wise_labels[0] not in bg_class:
        labels.append(frame_wise_labels[0])
        starts.append(0)
    for i in range(len(frame_wise_labels)):
        if frame_wise_labels[i] != last_label:
            if frame_wise_labels[i] not in bg_class:
                labels.append(frame_wise_labels[i])
                starts.append(i)
            if last_label not in bg_class:
                ends.append(i)
            last_label = frame_wise_labels[i]
    if last_label not in bg_class:
        ends.append(i + 1)
    return labels, starts, ends

def levenstein(p, y, norm=False):
    m_row = len(p)
    n_col = len(y)
    D = np.zeros([m_row+1, n_col+1], float)
    for i in range(m_row+1):
        D[i, 0] = i
    for i in range(n_col+1):
        D[0, i] = i
    for j in range(1, n_col+1):
        for i in range(1, m_row+1):
            if y[j-1] == p[i-1]:
                D[i, j] = D[i-1, j-1]
            else:
                D[i, j] = min(D[i-1, j]+1,
                              D[i, j-1]+1,
                              D[i-1, j-1]+1)
    if norm:
        score = (1 - D[-1, -1]/max(m_row, n_col)) * 100
    else:
        score = D[-1, -1]
    return score

def f_score(recognized, ground_truth, overlap, bg_class=["background"]):
    p_label, p_start, p_end = get_labels_start_end_time(recognized, bg_class)
    y_label, y_start, y_end = get_labels_start_end_time(ground_truth, bg_class)

    tp = 0
    fp = 0
    hits = np.zeros(len(y_label))

    for j in range(len(p_label)):
        intersection = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        IoU = (1.0*intersection / union)*([p_label[j] == y_label[x] for x in range(len(y_label))])
        
        # Get the best scoring segment
        idx = np.array(IoU).argmax()
        if IoU[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
            
    fn = len(y_label) - sum(hits)
    return float(tp), float(fp), float(fn)

class Evaluator:
    def __init__(self, thresholds=[0.1, 0.25, 0.5]):
        self.thresholds = thresholds
        self.acc = 0.0
        self.edit = 0.0
        self.f1 = {t: 0.0 for t in self.thresholds}
        self.count = 0

    def add_prediction(self, pred, gt):
        self.count += 1
        # Accuracy
        self.acc += 100 * np.mean(pred == gt)
        # Edit
        p_label, _, _ = get_labels_start_end_time(pred)
        y_label, _, _ = get_labels_start_end_time(gt)
        self.edit += levenstein(p_label, y_label, norm=True)
        # F1
        for t in self.thresholds:
            tp, fp, fn = f_score(pred, gt, t)
            precision = tp / (tp + fp) if tp + fp > 0 else 0
            recall = tp / (tp + fn) if tp + fn > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
            self.f1[t] += f1 * 100

    def get_metrics(self):
        metrics = {
            'Accuracy': self.acc / self.count if self.count > 0 else 0,
            'Edit': self.edit / self.count if self.count > 0 else 0,
        }
        for t in self.thresholds:
            metrics[f'F1@{int(t*100)}'] = self.f1[t] / self.count if self.count > 0 else 0
        return metrics
