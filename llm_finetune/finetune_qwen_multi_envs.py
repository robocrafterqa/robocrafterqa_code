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
from typing import Dict, List, Optional
from pathlib import Path
from collections import defaultdict

class QwenMultiEnvFineTuner:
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
            wandb.init(project="qwen-multi-env-finetune")
        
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
    
    def load_multi_env_data(
        self, 
        base_dir: str,
        environments: Optional[List[str]] = None,
        difficulties: List[str] = ["easy", "hard"],
        data_type: str = "train",
        pattern_suffix: str = "_2_norepeat"
    ) -> List[Dict]:
        """
        Load data from multiple environments.
        
        Args:
            base_dir: Base directory containing environment folders
            environments: List of environment names to include (None = all)
            difficulties: List of difficulties to include (e.g., ["easy", "hard"])
            data_type: Type of data to load ("train", "val", "test")
            pattern_suffix: Suffix pattern for files (default "_2_norepeat")
        
        Returns:
            List of all QA pairs from selected environments
        """
        base_path = Path(base_dir)
        all_data = []
        stats = defaultdict(lambda: defaultdict(int))
        
        # Get all environment directories if not specified
        if environments is None:
            env_dirs = [d for d in base_path.iterdir() if d.is_dir()]
            environments = [d.name for d in env_dirs]
        else:
            env_dirs = [base_path / env for env in environments if (base_path / env).exists()]
        
        print(f"\nLoading {data_type} data from {len(environments)} environments...")
        print(f"Environments: {', '.join(environments)}")
        print(f"Difficulties: {', '.join(difficulties)}")
        
        for env_name in tqdm(environments, desc=f"Loading {data_type} environments"):
            env_path = base_path / env_name
            if not env_path.exists():
                print(f"Warning: Environment path {env_path} does not exist, skipping...")
                continue
            
            for difficulty in difficulties:
                # Construct file pattern
                file_pattern = f"{env_name}_QA_better_{difficulty}{pattern_suffix}_{data_type}.json"
                file_path = env_path / file_pattern
                
                if file_path.exists():
                    try:
                        with open(file_path, 'r') as f:
                            data = json.load(f)
                            # Add metadata to each example
                            for item in data:
                                item['environment'] = env_name
                                item['difficulty'] = difficulty
                            all_data.extend(data)
                            stats[env_name][difficulty] = len(data)
                            print(f"  Loaded {len(data)} examples from {file_path.name}")
                    except Exception as e:
                        print(f"  Error loading {file_path}: {e}")
                else:
                    print(f"  File not found: {file_path}")
        
        # Print statistics
        print(f"\n{data_type.capitalize()} Data Statistics:")
        print("-" * 50)
        total = 0
        for env in sorted(stats.keys()):
            env_total = sum(stats[env].values())
            total += env_total
            details = ", ".join([f"{diff}: {count}" for diff, count in sorted(stats[env].items())])
            print(f"{env:20s}: {env_total:6d} ({details})")
        print("-" * 50)
        print(f"{'Total':20s}: {total:6d}")
        
        return all_data
    
    def prepare_dataset_multi_env(
        self,
        base_dir: str,
        environments: Optional[List[str]] = None,
        difficulties: List[str] = ["easy", "hard"],
        include_val: bool = True,
        pattern_suffix: str = "_2_norepeat",
        shuffle: bool = True
    ) -> DatasetDict:
        """
        Prepare datasets from multiple environments.
        
        Args:
            base_dir: Base directory containing environment folders
            environments: List of environment names to include (None = all)
            difficulties: List of difficulties to include
            include_val: Whether to include validation data
            pattern_suffix: Suffix pattern for files
            shuffle: Whether to shuffle the combined dataset
        
        Returns:
            DatasetDict with train and optionally validation datasets
        """
        
        # Load training data
        train_data = self.load_multi_env_data(
            base_dir=base_dir,
            environments=environments,
            difficulties=difficulties,
            data_type="train",
            pattern_suffix=pattern_suffix
        )
        
        if not train_data:
            raise ValueError("No training data found!")
        
        # Create training dataset
        train_dataset = Dataset.from_list(train_data)
        if shuffle:
            train_dataset = train_dataset.shuffle(seed=42)
        
        train_dataset = train_dataset.map(
            self.format_qa_for_instruct,
            remove_columns=[col for col in train_dataset.column_names if col not in ['text']],
            desc="Formatting training data"
        )
        
        datasets = {"train": train_dataset}
        
        # Load validation data if requested
        if include_val:
            val_data = self.load_multi_env_data(
                base_dir=base_dir,
                environments=environments,
                difficulties=difficulties,
                data_type="val",
                pattern_suffix=pattern_suffix
            )
            
            if val_data:
                val_dataset = Dataset.from_list(val_data)
                if shuffle:
                    val_dataset = val_dataset.shuffle(seed=42)
                
                val_dataset = val_dataset.map(
                    self.format_qa_for_instruct,
                    remove_columns=[col for col in val_dataset.column_names if col not in ['text']],
                    desc="Formatting validation data"
                )
                datasets["validation"] = val_dataset
            else:
                print("Warning: No validation data found!")
        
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
        base_dir: str,
        environments: Optional[List[str]] = None,
        difficulties: List[str] = ["easy", "hard"],
        include_val: bool = True,
        pattern_suffix: str = "_2_norepeat",
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        warmup_steps: int = 100,
        logging_steps: int = 10,
        save_steps: int = 100,
        eval_steps: int = 100,
        gradient_accumulation_steps: int = 4,
        shuffle: bool = True
    ):
        """Fine-tune the model with LoRA on multi-environment data."""
        
        # Prepare datasets
        print("Loading and preparing multi-environment datasets...")
        datasets = self.prepare_dataset_multi_env(
            base_dir=base_dir,
            environments=environments,
            difficulties=difficulties,
            include_val=include_val,
            pattern_suffix=pattern_suffix,
            shuffle=shuffle
        )
        
        # Tokenize datasets
        print("\nTokenizing datasets...")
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
            eval_steps=eval_steps if include_val and "validation" in datasets else None,
            eval_strategy="steps" if include_val and "validation" in datasets else "no",
            save_strategy="steps",
            load_best_model_at_end=include_val and "validation" in datasets,
            metric_for_best_model="eval_loss" if include_val and "validation" in datasets else None,
            greater_is_better=False,
            push_to_hub=False,
            report_to=["wandb"] if self.use_wandb else ["none"],
            run_name="qwen_multi_env_finetune",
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
        print("\nStarting training...")
        trainer.train()
        
        # Save the final model
        print(f"\nSaving model to {self.output_dir}")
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
    parser = argparse.ArgumentParser(description="Fine-tune Qwen model with LoRA on multi-environment QA pairs")
    
    # Data arguments
    parser.add_argument("--base_dir", type=str, required=True, 
                       help="Base directory containing environment folders")
    parser.add_argument("--environments", nargs="+", type=str, default=None,
                       help="List of environment names to include (e.g., Walker-v0 Balancer-v0). If not specified, all environments will be used.")
    parser.add_argument("--difficulties", nargs="+", type=str, default=["easy", "hard"],
                       help="List of difficulties to include (default: easy hard)")
    parser.add_argument("--pattern_suffix", type=str, default="_2_norepeat",
                       help="Suffix pattern for file names (default: _2_norepeat)")
    parser.add_argument("--no_val", action="store_true",
                       help="Skip loading validation data")
    parser.add_argument("--no_shuffle", action="store_true",
                       help="Don't shuffle the combined dataset")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Base model name from HuggingFace")
    parser.add_argument("--output_dir", type=str, default="./qwen_multi_env_lora",
                       help="Output directory for the fine-tuned model")
    
    # Training arguments
    parser.add_argument("--num_epochs", type=int, default=6,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Training batch size per device")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                       help="Gradient accumulation steps")
    parser.add_argument("--warmup_steps", type=int, default=100,
                       help="Number of warmup steps")
    parser.add_argument("--logging_steps", type=int, default=10,
                       help="Log every N steps")
    parser.add_argument("--save_steps", type=int, default=100,
                       help="Save checkpoint every N steps")
    parser.add_argument("--eval_steps", type=int, default=100,
                       help="Evaluate every N steps")
    
    # Other arguments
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
    print("="*60)
    print("Multi-Environment Qwen LoRA Fine-Tuning")
    print("="*60)
    
    fine_tuner = QwenMultiEnvFineTuner(
        model_name=args.model_name,
        output_dir=args.output_dir,
        use_4bit=args.use_4bit,
        use_wandb=args.use_wandb
    )
    
    # Train the model
    trainer = fine_tuner.train(
        base_dir=args.base_dir,
        environments=args.environments,
        difficulties=args.difficulties,
        include_val=not args.no_val,
        pattern_suffix=args.pattern_suffix,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        shuffle=not args.no_shuffle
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
    
    print("\n" + "="*60)
    print("Fine-tuning completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()