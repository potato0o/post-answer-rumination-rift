from typing import Optional


def safe_normalize(vector, eps=1e-8):
    import torch

    norm = torch.linalg.vector_norm(vector.float())
    if float(norm) <= eps:
        return None
    return vector.float() / norm


def mean_hidden(hidden_matrix):
    return hidden_matrix.float().mean(dim=0)


def compute_state_direction(E_hidden, R_hidden):
    return mean_hidden(E_hidden) - mean_hidden(R_hidden)


def compute_content_basis(C_hidden, rank):
    import torch

    matrix = C_hidden.float()
    if matrix.ndim != 2 or matrix.shape[0] < 2 or int(rank) <= 0:
        return None
    matrix = matrix - matrix.mean(dim=0, keepdim=True)
    if safe_normalize(matrix.reshape(-1)) is None:
        return None
    _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    return vh[: min(int(rank), vh.shape[0])].T.contiguous()


def remove_content_subspace(direction, basis):
    if basis is None:
        return direction.float()
    direction = direction.float()
    return direction - basis @ (basis.T @ direction)


def compute_velocity(hidden_sequence):
    if hidden_sequence.shape[0] < 2:
        return None
    return (hidden_sequence[1:].float() - hidden_sequence[:-1].float()).mean(dim=0)


def compute_trajectory_direction(E_hidden, R_hidden):
    e_velocity = compute_velocity(E_hidden)
    r_velocity = compute_velocity(R_hidden)
    if e_velocity is None or r_velocity is None:
        return None
    return e_velocity - r_velocity


def combine_vectors(v_state, v_traj, beta, eps=1e-8):
    if v_state is None:
        return None
    combined = v_state.float()
    if v_traj is not None:
        combined = combined + float(beta) * v_traj.float()
    return safe_normalize(combined, eps=eps)
