import os
import json
import glob
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
import argparse
from tqdm import tqdm
import wandb
from typing import Dict, List

class QwenLoRAFineTuner:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        output_dir: str = "./qwen_lora_model",
        use_4bit: bool = False,
        use_wandb: bool = False
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.use_4bit = use_4bit
        self.use_wandb = use_wandb
        
        if self.use_wandb:
            wandb.init(project="qwen-lora-finetune")
        
        self.setup_model_and_tokenizer()
    
    def setup_model_and_tokenizer(self):
        """Initialize model and tokenizer with quantization if specified."""
        
        # Tokenizer setup
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Model quantization config for 4-bit
        bnb_config = None
        if self.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if not self.use_4bit else None
        )
        
        # Prepare model for k-bit training if using quantization
        if self.use_4bit:
            self.model = prepare_model_for_kbit_training(self.model)
        
        # Configure LoRA
        lora_config = LoraConfig(
            r=16,  # LoRA rank
            lora_alpha=32,  # LoRA alpha
            target_modules=[
                "q_proj",
                "k_proj", 
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj"
            ],
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        # Enable gradient checkpointing for memory efficiency
        self.model.enable_input_require_grads()
        self.model.gradient_checkpointing_enable()
    
    def format_qa_for_instruct(self, example: Dict) -> Dict:
        """
        Format QA pair for instruction tuning.
        Uses Qwen's chat template format.
        """
        question = example['question']
        answer = example['answer']
        
        # Create instruction format
        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers multiple choice questions accurately."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"The answer is {answer}."}
        ]
        
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        
        return {"text": text}
    
    def prepare_dataset(self, train_file: str, val_file: str = None) -> DatasetDict:
        """Load and prepare datasets from JSON files or directories."""
        
        # Load training data - support both single file and directory with pattern
        train_data = []
        if os.path.isdir(train_file):
            # Load all training files from directory
            import glob
            pattern = os.path.join(train_file, "**/train*.json")
            train_files = glob.glob(pattern, recursive=True)
            print(f"Found {len(train_files)} training files")
            for file in tqdm(train_files, desc="Loading training files"):
                with open(file, 'r') as f:
                    train_data.extend(json.load(f))
        elif '*' in train_file or '?' in train_file:
            # Support glob patterns
            import glob
            train_files = glob.glob(train_file)
            print(f"Found {len(train_files)} training files matching pattern")
            for file in tqdm(train_files, desc="Loading training files"):
                with open(file, 'r') as f:
                    train_data.extend(json.load(f))
        else:
            # Single file
            with open(train_file, 'r') as f:
                train_data = json.load(f)
        
        print(f"Total training examples: {len(train_data)}")
        
        # Create training dataset
        train_dataset = Dataset.from_list(train_data)
        train_dataset = train_dataset.map(
            self.format_qa_for_instruct,
            remove_columns=train_dataset.column_names,
            desc="Formatting training data"
        )
        
        datasets = {"train": train_dataset}
        
        # Load validation data if provided - support same patterns
        if val_file:
            val_data = []
            if os.path.isdir(val_file):
                import glob
                pattern = os.path.join(val_file, "**/val*.json")
                val_files = glob.glob(pattern, recursive=True)
                print(f"Found {len(val_files)} validation files")
                for file in tqdm(val_files, desc="Loading validation files"):
                    with open(file, 'r') as f:
                        val_data.extend(json.load(f))
            elif '*' in val_file or '?' in val_file:
                import glob
                val_files = glob.glob(val_file)
                print(f"Found {len(val_files)} validation files matching pattern")
                for file in tqdm(val_files, desc="Loading validation files"):
                    with open(file, 'r') as f:
                        val_data.extend(json.load(f))
            elif os.path.exists(val_file):
                with open(val_file, 'r') as f:
                    val_data = json.load(f)
            
            if val_data:
                print(f"Total validation examples: {len(val_data)}")
                val_dataset = Dataset.from_list(val_data)
                val_dataset = val_dataset.map(
                    self.format_qa_for_instruct,
                    remove_columns=val_dataset.column_names,
                    desc="Formatting validation data"
                )
                datasets["validation"] = val_dataset
        
        return DatasetDict(datasets)
    
    def tokenize_function(self, examples: Dict) -> Dict:
        """Tokenize the text data."""
        return self.tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt"
        )
    
    def train(
        self,
        train_file: str,
        val_file: str = None,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        warmup_steps: int = 100,
        logging_steps: int = 10,
        save_steps: int = 100,
        eval_steps: int = 100,
        gradient_accumulation_steps: int = 4
    ):
        """Fine-tune the model with LoRA."""
        
        # Prepare datasets
        print("Loading and preparing datasets...")
        datasets = self.prepare_dataset(train_file, val_file)
        
        # Tokenize datasets
        print("Tokenizing datasets...")
        tokenized_datasets = datasets.map(
            self.tokenize_function,
            batched=True,
            remove_columns=datasets["train"].column_names,
            desc="Tokenizing"
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            pad_to_multiple_of=8
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup_steps,
            learning_rate=learning_rate,
            fp16=True,
            logging_steps=logging_steps,
            save_steps=save_steps,
            eval_steps=eval_steps if val_file else None,
            eval_strategy="steps" if val_file else "no",
            save_strategy="steps",
            load_best_model_at_end=True if val_file else False,
            metric_for_best_model="eval_loss" if val_file else None,
            greater_is_better=False,
            push_to_hub=False,
            report_to=["wandb"] if self.use_wandb else ["none"],
            run_name="qwen_lora_finetune",
            logging_dir=f"{self.output_dir}/logs",
            save_total_limit=3,
            remove_unused_columns=False,
            label_names=["input_ids"],
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_datasets["train"],
            eval_dataset=tokenized_datasets.get("validation"),
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )
        
        # Start training
        print("Starting training...")
        trainer.train()
        
        # Save the final model
        print(f"Saving model to {self.output_dir}")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        
        # Save LoRA adapters separately
        lora_output_dir = f"{self.output_dir}/lora_adapters"
        self.model.save_pretrained(lora_output_dir)
        print(f"LoRA adapters saved to {lora_output_dir}")
        
        return trainer
    
    def merge_and_save_full_model(self, output_path: str = None):
        """Merge LoRA weights with base model and save."""
        if output_path is None:
            output_path = f"{self.output_dir}_merged"
        
        print(f"Merging LoRA weights and saving to {output_path}")
        
        # Merge LoRA weights
        merged_model = self.model.merge_and_unload()
        
        # Save merged model
        merged_model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        
        print(f"Merged model saved to {output_path}")
        return output_path
    
    def inference_example(self, question: str) -> str:
        """Run inference on a sample question."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers multiple choice questions accurately."},
            {"role": "user", "content": question}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
                top_p=0.95
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen model with LoRA on QA pairs")
    parser.add_argument("--train_file", type=str, required=True, 
                       help="Path to training JSON file")
    parser.add_argument("--val_file", type=str, default=None,
                       help="Path to validation JSON file")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Base model name from HuggingFace")
    parser.add_argument("--output_dir", type=str, default="./qwen_lora_model",
                       help="Output directory for the fine-tuned model")
    parser.add_argument("--num_epochs", type=int, default=6,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Training batch size per device")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                       help="Gradient accumulation steps")
    parser.add_argument("--use_4bit", action="store_true",
                       help="Use 4-bit quantization")
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    parser.add_argument("--merge_model", action="store_true",
                       help="Merge LoRA weights with base model after training")
    parser.add_argument("--test_question", type=str, default=None,
                       help="Test question for inference after training")
    
    args = parser.parse_args()
    
    # Initialize fine-tuner
    fine_tuner = QwenLoRAFineTuner(
        model_name=args.model_name,
        output_dir=args.output_dir,
        use_4bit=args.use_4bit,
        use_wandb=args.use_wandb
    )
    
    # Train the model
    trainer = fine_tuner.train(
        train_file=args.train_file,
        val_file=args.val_file,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps
    )
    
    # Optionally merge and save full model
    if args.merge_model:
        fine_tuner.merge_and_save_full_model()
    
    # Test inference if requested
    if args.test_question:
        print("\nTesting inference with the fine-tuned model:")
        print(f"Question: {args.test_question}")
        response = fine_tuner.inference_example(args.test_question)
        print(f"Response: {response}")
    
    print("\nFine-tuning completed successfully!")


if __name__ == "__main__":
    main()