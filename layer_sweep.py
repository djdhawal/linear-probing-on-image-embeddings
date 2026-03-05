import numpy as np
import matplotlib.pyplot as plt

from probes import MMProbe, LRProbe


def layer_sweep(
    activations: dict,
    labels: np.ndarray,
    layer_keys: list,
    train_frac: float = 0.8,
) -> dict:
    """
    For each layer, train MM and LR probes and report accuracies.

    Works for both ResNet (string layer keys like "layer1") and
    ViT (integer layer keys like 0, 1, 2, ...).

    Args:
        activations: Dict mapping layer key -> np.ndarray [n_samples, d_layer].
        labels: Binary labels array of shape [n_samples].
        layer_keys: Which layers to evaluate (strings or ints).
        train_frac: Fraction of data for training.

    Returns:
        {
            "layers": [...],
            "mm_train": [...], "mm_test": [...],
            "lr_train": [...], "lr_test": [...],
            "cosine_sim": [...],
        }
    """
    n = len(labels)
    n_train = int(n * train_frac)
    perm = np.random.permutation(n)
    train_idx, test_idx = perm[:n_train], perm[n_train:]
    train_labels = labels[train_idx]
    test_labels = labels[test_idx]

    results = {
        "layers": layer_keys,
        "mm_train": [], "mm_test": [],
        "lr_train": [], "lr_test": [],
        "cosine_sim": [],
    }

    for key in layer_keys:
        tr = activations[key][train_idx]
        te = activations[key][test_idx]

        mm = MMProbe.from_data(tr, train_labels)
        lr = LRProbe.from_data(tr, train_labels)

        results["mm_train"].append(mm.accuracy(tr, train_labels))
        results["mm_test"].append(mm.accuracy(te, test_labels))
        results["lr_train"].append(lr.accuracy(tr, train_labels))
        results["lr_test"].append(lr.accuracy(te, test_labels))

        d_mm = mm.direction / (np.linalg.norm(mm.direction) + 1e-10)
        d_lr = lr.direction / (np.linalg.norm(lr.direction) + 1e-10)
        cos_sim = np.dot(d_mm, d_lr)
        results["cosine_sim"].append(cos_sim)

        print(
            f"{str(key):20s}  dim={tr.shape[1]:5d} | "
            f"MM: train={results['mm_train'][-1]:.4f} test={results['mm_test'][-1]:.4f} | "
            f"LR: train={results['lr_train'][-1]:.4f} test={results['lr_test'][-1]:.4f} | "
            f"cos(MM,LR)={cos_sim:.4f}"
        )

    return results


def plot_layer_sweep(results: dict, model_name: str = "Model"):
    """Plot probe accuracy and direction similarity across layers."""
    layers = results["layers"]
    x = range(len(layers))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy plot
    ax1.plot(x, results["mm_test"], "o-", label="MM Probe (test)", color="blue")
    ax1.plot(x, results["lr_test"], "s-", label="LR Probe (test)", color="red")
    ax1.plot(x, results["mm_train"], "o--", label="MM Probe (train)", color="blue", alpha=0.4)
    ax1.plot(x, results["lr_train"], "s--", label="LR Probe (train)", color="red", alpha=0.4)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"{model_name} — Probe Accuracy by Layer")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels([str(l) for l in layers])

    # Cosine similarity plot
    ax2.bar(x, results["cosine_sim"], color="green", alpha=0.7)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Cosine Similarity")
    ax2.set_title(f"{model_name} — Direction Agreement (MM vs LR)")
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([str(l) for l in layers])
    ax2.set_ylim(-1, 1)

    plt.tight_layout()
    plt.show()


# ===========================
# Usage examples
# ===========================
if __name__ == "__main__":
    from setup import extract_resnet_embeddings, extract_vit_embeddings

    # --- ResNet example ---
    # resnet = ...          # your loaded ResNet model (on device, eval mode)
    # preprocess = ...      # torchvision transform
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # all_samples = [...]   # list of (path_in_zip, label) tuples
    # archive_path = "..."  # path to zip file
    #
    # layers = ["layer1", "layer2", "layer3", "layer4"]
    # result = extract_resnet_embeddings(
    #     all_samples, resnet, preprocess, layers, device,
    #     batch_size=128, archive_path=archive_path,
    # )
    # sweep = layer_sweep(result["activations"], result["labels"], layers)
    # plot_layer_sweep(sweep, model_name="ResNet")

    # --- ViT example ---
    # from transformers import ViTModel, ViTImageProcessor
    # vit = ViTModel.from_pretrained("google/vit-base-patch16-224").to(device).eval()
    # processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    #
    # layers = list(range(12))  # ViT-Base has 12 transformer blocks
    # result = extract_vit_embeddings(
    #     all_samples, vit, processor, layers, device,
    #     batch_size=64, archive_path=archive_path,
    # )
    # sweep = layer_sweep(result["activations"], result["labels"], layers)
    # plot_layer_sweep(sweep, model_name="ViT")
    pass
