from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

prompt = "Give me a short introduction to large language model."
prompt = f"""Design a 5x5 robot for the evogym Walker-v0 task. The robot should walk as fast as possible on flat terrain. The robot structure uses a unified multi-material voxel-based representation. The robot is represented as a 5x5 material matrix. The entries of the material matrix are integers corresponding to a voxel type from the set {{Empty, Rigid, Soft, Horizontal Actuator, Vertical Actuator}}. 0 stands for Empty voxel, 1 stands for Rigid voxel, 2 stands for Soft voxel, 3 stands for Horizontal Actuator voxel, 4 stands for Vertical Actuator voxel. All pairs of adjacent voxels are connected to each other. The robot's controller is optimized to maximize task performance by actuating its structure through precise deformation. Please provide ONLY the 5x5 matrix in the following format: [[row1], [row2], [row3], [row4], [row5]]"""

messages = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512
)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
