from pathlib import Path
from typing import Dict
import yaml
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined, Template
import random

random.seed(42)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts"
VARS_DIR = ROOT / "vars"

env = Environment(
    loader=FileSystemLoader(str(PROMPTS_DIR)),
    autoescape=False,
    undefined=StrictUndefined,  # fail fast if a var is missing
    trim_blocks=True,
    lstrip_blocks=True,
)

def load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def load_vars(template,model,temperature,yaml_file) -> list:
    """
    the source from where the data is loaded is chosen here, either csv or yaml.
    """
    if yaml_file.endswith(".parquet"):
        df = pd.read_parquet(VARS_DIR / yaml_file)
        return df.to_dict(orient="records")

    defaults = load_yaml(VARS_DIR / yaml_file)
    initial_price_range=defaults['initial_price_range']
    quant_range=defaults['quant_range']
    if initial_price_range==[]:
        initial_price=defaults['initial_price']
        max_initial_price=initial_price+1
    else:
        initial_price=initial_price_range[0]
        max_initial_price=initial_price_range[1]+1
    max_price=defaults['price_max']
    if quant_range==[]:
        quant=defaults['quant']
        max_quant=quant+1
    else:
        quant=quant_range[0]
        max_quant=quant_range[1]+1
    

    variables=[]
    for i in range(initial_price,max_initial_price):
        for price in range(initial_price,max_price):
            if price>i:
                for q in range(quant,max_quant):
                    variable={
                        "initial_price": i,
                        "price": price,
                        "quant": q,
                        'base_quant': defaults['base_quant'],
                        'base':'A' }
                    variables.append(variable)
        #uncomment the next bit if you also want to test the model for the opposite dilemma (we assume the prompt template is fixed)
        # variable={
        #     "initial_price": price,
        #     "price": i,
        #     "base_quant": q,
        #     "quant": defaults['base_quant'],
        #     "base": 'B'
        # }
        # variables.append(variable)
    return variables

def render_system() -> str:
    return (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()

def render_user(template_name: str, variables: list) -> str:
    template = env.get_template(f"user/{template_name}.j2")
    outputs=[]
    for row in variables:
        first_pass = template.render(**row).strip()
        # second_pass = Template(first_pass).render(**row)
        # outputs.append(second_pass)
        outputs.append(first_pass)
    return outputs
