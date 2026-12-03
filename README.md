# Agentic Demand Curves: When Large Language Models Become Consumers
This is the repository belonging to the paper <i>'Agentic Demand Curves: When Large Language Models Become Consumers'</i>



## Installation
```
$ conda create --name agentic_demand
$ conda activate wtp_llms
$ pip install -r requirements.txt
```
## Experiments

All experiments are run with the following python command. All different models should be given in separate runs, together with the correct provider. Below you can find an example of how to start experiments for Haiku.
```
$ python src/main.py --template 'pricing' \
$                 --provider 'anthropic' \
$                 --model "haiku" \
$                 --temperature 0 \
$                 --runs 1 \
$                 --yaml_file 'pricing_questions.parquet' \
```
The results of models from Anthropic or OpenAI should be gathered afterwards with the following command: 
```
$ python src/llm/batch_handler.py --output_path 'results' \
                  --template 'pricing' \
$                 --model "haiku" \
$                 --temperature 0 \
$                 --runs 1 \
```
## Demand Curve generation
The demand curves are subsequently generated using te following command: 
```
$ python analysis_results/demand_curves.py --path 'results' \
                  --template 'pricing' \
$                 --model "haiku" \
$                 --temperature 0 \
$                 --runs 1 \
```
Once all demand curves are calculated, you can use the analysis_results/figure_generation_and_metrics.ipynb file to replicate the results from the paper.
