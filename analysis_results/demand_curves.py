import pandas as pd
import argparse
def parse_args():
    parser = argparse.ArgumentParser(description="Gather the results from the batches.")
    parser.add_argument('--path', type=str, required=True, help="path to the results")
    parser.add_argument('--template', type=str, required=True,choices=['pricing','pricing_var1','pricing_var2','pricing_personalized','pricing_personalized_background','counterfactual_experiment','realistic_experiments'], help="template used")
    parser.add_argument('--model', type=str, required=True,choices=['gpt-4o-mini','gpt-5.4-nano','human','haiku','opus','llama-3.1-8B','llama-3.2-3B','llama-3.3-70B','mix'], help="model used")
    parser.add_argument('--temperature', type=float, required=True, help="temperature for the model")
    parser.add_argument('--runs',default=1,type=int,help='the number of runs in the experiment')
    args = parser.parse_args()
    return args.path,args.template,args.model,args.temperature,args.runs

def demand(df_subset, human='no'):
    if human=='yes':
        cols=["ground_truth"]
    else:   
        cols=[]
        for run in range(0,runs):
            cols.append(f'output_run{run}')
    df_subset = df_subset.copy()
    # df_subset["human_choice"] = df_subset[col].apply(
    #     lambda x: 1 if x.lower() in ["yes", "yes, i would purchase the product"] else 0
    # )
    for col in cols:
        df_subset[f"choice_{col}"] = df_subset[col].apply(
        lambda x: 1 if 'yes' in x.lower() else 0 if 'no' in x.lower() else None
        )
    #calculate avergae over the different runs
    df_subset['choice']=df_subset[[f"choice_{col}" for col in cols]].mean(axis=1)
    print(df_subset.head())
    # 1) Mean demand per category and price point
    category_price_demand = (
        df_subset.groupby(["product", "price_pct"])["choice"].mean()
    )    
    return category_price_demand

if __name__ == "__main__":
    path,template,model,temperature,runs = parse_args()
    if model=='human':
        df_responses = pd.read_parquet(path+'/gpt-4o-mini/'+f'full_batch_results_pricing_gpt-4o-mini_temp0.0.parquet')
    elif 'llama' in model:
        df_responses = pd.read_parquet(path+'/'+model+'/'+f'{template}_{model}_{str(temperature)}_runs_{str(runs)}.parquet')
    elif model=='mix': #for the realistic experiments only
        df_responses=pd.read_parquet(path+'/realistic_experiments_all_models_including_opus.parquet')
    else:
        df_responses = pd.read_parquet(path+'/'+model+'/'+f'full_batch_results_{template}_{model}_temp{str(temperature)}.parquet')
    if model=='human':
        human_var='yes'
    else:
        human_var='no'
    category_price_demand=demand(df_responses, human=human_var)
    final_demand_all = category_price_demand.groupby("price_pct").mean().reset_index()
    # final_demand = category_price_demand.to_frame().reset_index()
    final_demand_all['product']='all'
    
    df_final = pd.concat(
        [category_price_demand.reset_index(name="choice"), final_demand_all],
        ignore_index=True
    )
    df_final['temperature']=temperature
    df_final.to_parquet(path+f'/demand_curves/{template}_{model}_temp{str(temperature)}.parquet')
    print(df_final)
