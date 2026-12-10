"""Loss cho Knowledge Distillation (Hinton et al., 2015) + feature distillation (FitNets / Attention Transfer)."""
import torch
import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, targets, T=4.0, alpha=0.5, return_parts=False):
    """L = alpha * T^2 * KL( softmax(z_t/T) || softmax(z_s/T) ) + (1 - alpha) * CE(z_s, y)

    - Soft loss: KL divergence giữa phân phối "làm mềm" bởi temperature T của teacher và student.
      KL(p_t || p_s) = sum_i p_t,i * (log p_t,i - log p_s,i), lấy trung bình theo batch.
      Nhân T^2 vì gradient của soft loss theo logits tỉ lệ 1/T^2 -> giữ độ lớn gradient cân bằng với hard loss
      khi thay đổi T.
    - Hard loss: cross-entropy với nhãn thật (T = 1).
    - alpha: trọng số của soft loss.
    """
    teacher_logits = teacher_logits.detach().float()
    student_logits = student_logits.float()

    log_p_s = F.log_softmax(student_logits / T, dim=1)
    log_p_t = F.log_softmax(teacher_logits / T, dim=1)
    p_t = log_p_t.exp()
    soft = (p_t * (log_p_t - log_p_s)).sum(dim=1).mean() * (T * T)

    hard = F.cross_entropy(student_logits, targets)
    loss = alpha * soft + (1.0 - alpha) * hard
    if return_parts:
        return loss, {"soft": soft.detach(), "hard": hard.detach()}
    return loss


# ----------------------------------------------------------------------------- bonus: intermediate features
def _match_spatial(s, t):
    if s.shape[-2:] != t.shape[-2:]:
        s = F.adaptive_avg_pool2d(s, t.shape[-2:])
    return s


def fitnet_loss(adapted_s_feats: dict, t_feats: dict, pairs):
    """FitNets hint loss: ||r(f_s) - f_t||^2 giữa regressor(feature student) và feature teacher.
    Chuẩn hoá L2 theo chiều channel tại từng vị trí để loss không phụ thuộc biên độ activation của teacher;
    tổng theo channel, trung bình theo (batch, H, W) -> loss nằm trong [0, 4]."""
    loss = 0.0
    for s_name, t_name in pairs:
        s = _match_spatial(adapted_s_feats[s_name].float(), t_feats[t_name])
        t = t_feats[t_name].detach().float()
        loss = loss + (F.normalize(s, dim=1) - F.normalize(t, dim=1)).pow(2).sum(dim=1).mean()
    return loss / len(pairs)


def attention_map(f, p=2):
    """Zagoruyko & Komodakis: A = normalize( mean_c |f|^p ) flatten theo không gian. Không cần adapter."""
    return F.normalize(f.float().pow(p).mean(dim=1).flatten(1), dim=1)


def attention_transfer_loss(s_feats: dict, t_feats: dict, pairs):
    loss = 0.0
    for s_name, t_name in pairs:
        s = _match_spatial(s_feats[s_name], t_feats[t_name])
        loss = loss + (attention_map(s) - attention_map(t_feats[t_name].detach())).pow(2).sum(dim=1).mean()
    return loss / len(pairs)


if __name__ == "__main__":
    # so với F.kl_div của PyTorch để kiểm tra cài đặt tay
    torch.manual_seed(0)
    s, t, y = torch.randn(8, 10), torch.randn(8, 10), torch.randint(0, 10, (8,))
    for T in (1, 2, 5, 10):
        _, parts = distillation_loss(s, t, y, T=T, alpha=0.5, return_parts=True)
        ref = F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="batchmean") * T * T
        assert torch.allclose(parts["soft"], ref, atol=1e-5), (parts["soft"], ref)
        print(f"T={T:2d}: soft={parts['soft']:.5f} (F.kl_div={ref:.5f}) hard={parts['hard']:.5f}")
    print("OK: distillation_loss khớp F.kl_div")
