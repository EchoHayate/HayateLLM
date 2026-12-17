from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_orthonormal_row_basis(adapter_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    bases: dict[str, torch.Tensor] = {}
    for key, mat in adapter_dict.items():
        if not key.endswith(".adapter_a"):
            continue
        prefix = key[: -len(".adapter_a")]
        a_f32 = mat.detach().float()
        q_cols, _r = torch.linalg.qr(a_f32.t(), mode="reduced")
        bases[prefix] = q_cols.t().contiguous()
    return bases


@torch.no_grad()
def project_adapter_a_orthogonal(
    err_adapter_a: torch.Tensor,
    orthonormal_basis: torch.Tensor,
) -> torch.Tensor:
    orig_dtype = err_adapter_a.dtype
    w = err_adapter_a.float()
    q = orthonormal_basis.to(device=w.device, dtype=torch.float32)
    overlap = (w @ q.t()) @ q
    return (w - overlap).to(dtype=orig_dtype)


@torch.no_grad()
def compute_prior_logit_drift(
    base_shell_logits: torch.Tensor,
    adapted_shell_logits: torch.Tensor,
) -> torch.Tensor:
    diff = adapted_shell_logits.detach().float() - base_shell_logits.detach().float()
    while diff.dim() > 1:
        diff = diff.mean(dim=0)
    return diff.contiguous()


@torch.no_grad()
def apply_logit_debiasing(
    logits: torch.Tensor,
    prior_drift: torch.Tensor | None,
    beta: float = 0.0,
) -> torch.Tensor:
    if prior_drift is None or abs(float(beta)) <= 1e-8:
        return logits
    shift = prior_drift.to(device=logits.device, dtype=logits.dtype) * float(beta)
    return logits - shift


@dataclass
class BlindErrataMicroIndex:
    errata_lines: list[str]
    embeddings: torch.Tensor
    total_probes: int
    mastered_dropped_count: int

    @classmethod
    @torch.no_grad()
    def from_self_audit_records(
        cls,
        audit_records: list[dict],
        candidate_embeddings: torch.Tensor,
    ) -> "BlindErrataMicroIndex":
        if len(audit_records) != int(candidate_embeddings.shape[0]):
            raise ValueError("audit_records length must match candidate_embeddings rows")
        kept_lines: list[str] = []
        kept_indices: list[int] = []
        seen_lines: set[str] = set()
        mastered = 0
        for idx, rec in enumerate(audit_records):
            if bool(rec.get("student_correct", False)):
                mastered += 1
                continue
            line = str(rec["errata_line"]).strip()
            if not line or line in seen_lines:
                continue
            seen_lines.add(line)
            kept_lines.append(line)
            kept_indices.append(idx)

        if kept_indices:
            sub_emb = candidate_embeddings[kept_indices].detach().float()
            norm_emb = F.normalize(sub_emb, p=2, dim=-1).cpu()
        else:
            dim = int(candidate_embeddings.shape[1]) if candidate_embeddings.ndim == 2 else 1
            norm_emb = torch.zeros((0, dim), dtype=torch.float32)

        return cls(
            errata_lines=kept_lines,
            embeddings=norm_emb,
            total_probes=len(audit_records),
            mastered_dropped_count=mastered,
        )

    @torch.no_grad()
    def retrieve_topk(self, query_embedding: torch.Tensor, top_k: int = 3) -> list[str]:
        if not self.errata_lines or int(top_k) <= 0:
            return []
        q_norm = F.normalize(query_embedding.detach().float().view(1, -1).cpu(), p=2, dim=-1)
        sims = (q_norm @ self.embeddings.t()).squeeze(0)
        k_use = min(int(top_k), len(self.errata_lines))
        top_idx = torch.topk(sims, k=k_use, dim=-1).indices.tolist()
        return [self.errata_lines[i] for i in sorted(top_idx)]

    def resident_bytes(self) -> int:
        emb_bytes = int(self.embeddings.numel()) * 2
        txt_bytes = sum(len(s.encode("utf-8")) for s in self.errata_lines)
        return emb_bytes + txt_bytes
