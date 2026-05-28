"""Update Gutenberg dataset card on HuggingFace."""
import sys
sys.path.insert(0, "scripts")
from upload_to_hf import create_dataset_card
from huggingface_hub import HfApi

api = HfApi()

repo_id = "raj2708/gutenberg-books-en"
print(f"Updating card for {repo_id}...")

api.upload_file(
    path_or_fileobj=create_dataset_card("gutenberg").encode("utf-8"),
    path_in_repo="README.md",
    repo_id=repo_id,
    repo_type="dataset",
)

print(f"✅ Done! Check: https://huggingface.co/datasets/{repo_id}")
