import os

MODEL_TAG = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_NICK_NAME = "qwen2.5-1.5b"




CHECKPOINT_DIR="./checkpoint"
BENCHMARKS_DIR="./benchmarks"
LOG_DIR = "./logs"
LOG_SERVER_DIR = f"{LOG_DIR}/server"

DATA_DIR="./data"
DATA_RAW_DIR=f"{DATA_DIR}/raw/"

CHECKPOINT_BASE_DIR = f"{MODEL_NICK_NAME}-base"
CHECKPOINT_FINETUNED_DIR = f"{MODEL_NICK_NAME}-finetuned-ep-"

REFLECT_VLLM_IP="0.0.0.0"
REFLECT_VLLM_PORT="8000"
REFLECT_VLLM_API_KEY="nothingheretosee"

# Tools, Setters, Getters

def create_project():
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    os.makedirs(BENCHMARKS_DIR,exist_ok=True)
    os.makedirs(LOG_DIR,exist_ok=True)
    os.makedirs(LOG_SERVER_DIR,exist_ok=True)
    os.makedirs(DATA_DIR,exist_ok=True)
    os.makedirs(DATA_RAW_DIR,exist_ok=True)
    
def get_checkpoint_base():
    return f"{CHECKPOINT_DIR}/{CHECKPOINT_BASE_DIR}" , CHECKPOINT_BASE_DIR

def get_checkpoint_finetuned(ep :int | None = None, verbose = False):
    ft_cp_epochs = [d for d in os.listdir(CHECKPOINT_DIR) if 'finetuned-ep-' in d]
    if verbose:
        print(f'All checkpoints: {ft_cp_epochs}')
    all_eps = [int(chs.split('-')[-1]) for chs in ft_cp_epochs]
    if verbose:
        print(f'All epoch numbers: {sorted(all_eps)}')
    if ep is not None:
        if ep in all_eps:
            if verbose:
                print(f'EP {ep} in {sorted(all_eps)}')
            return f"{CHECKPOINT_DIR}/{CHECKPOINT_FINETUNED_DIR}{ep:03d}", f"{CHECKPOINT_FINETUNED_DIR}{ep:03d}"
        else:
            raise Exception(f"Can't find the checkpoint {CHECKPOINT_DIR}/{CHECKPOINT_FINETUNED_DIR}{ep:03d},{CHECKPOINT_FINETUNED_DIR}{ep:03d}")
    if len(all_eps) == 0:
        raise Exception(f'No Fintuned Checkpoints yet, finetune and save model at {CHECKPOINT_DIR}/{CHECKPOINT_FINETUNED_DIR}{ep:03d},{CHECKPOINT_FINETUNED_DIR}{ep:03d}')
    return f"{CHECKPOINT_DIR}/{CHECKPOINT_FINETUNED_DIR}{max(all_eps):03d}", f"{CHECKPOINT_FINETUNED_DIR}{max(all_eps):03d}"

def create_checkpoint_base(ep :int):    
    return get_checkpoint_base()

def create_checkpoint_finetuned(ep :int):    
    return f"{CHECKPOINT_DIR}/{CHECKPOINT_FINETUNED_DIR}{ep:03d}", f"{CHECKPOINT_FINETUNED_DIR}{ep:03d}"



def test_connection(model_to_ping=None):
    from openai import OpenAI
    client = OpenAI(base_url=f"http://{REFLECT_VLLM_IP}:{REFLECT_VLLM_PORT}/v1", api_key=REFLECT_VLLM_API_KEY)
    if model_to_ping is None:
        model_tag_name = MODEL_TAG
    elif model_to_ping=='base':
        model_tag_name = get_checkpoint_base()[1]
    elif model_to_ping=='finetuned':
        model_tag_name = get_checkpoint_finetuned()[1]
        
    print(f"Pinging local server at {client.base_url}...")
    try:
        models = client.models.list()
        available_models = [m.id for m in models.data]
        
        if model_tag_name in available_models:
            print(f"✅ Model '{model_tag_name}' is loaded on the server.")
        else:
            print(f"⚠️ Warning: '{model_tag_name}' not found. Available models: {available_models}")

        test_prompt = "The capital of France is"
        max_tokens_allowed = 24
        print(f"\nSending a test prompt...\n[info] Question:{test_prompt}")
        response = client.completions.create(
            model=model_tag_name,
            prompt="The capital of France is",
            max_tokens=max_tokens_allowed,
            temperature=0.1
        )
        
        print(f"[info] Response: {response.choices[0].text.strip()}\n\n✅ Server is alive and generating!")

    except Exception as e:
        print("\n❌ Failed to communicate with the server.")
        print(f"Error details: {e}")
        raise Exception('LLM Server Not Alive!')



if __name__ == '__main__':
    create_project()
    print(get_checkpoint_base())
    print(get_checkpoint_finetuned())
    # print(get_checkpoint_finetuned(4))
    print(get_checkpoint_finetuned(201))