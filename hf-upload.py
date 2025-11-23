from huggingface_hub import HfApi
 
api = HfApi(token="hf_CUSJNJ****************")
api.upload_folder(
    folder_path="output/final_pirate_model",
    repo_id="Frank0010/demo",
    repo_type="model"
)
