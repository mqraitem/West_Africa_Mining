import os 

records_dir = "records"


# ###############################################################
# # * Prithvi Random
# ###############################################################
load_checkpoint = False
for freeze in [False]:
    for batch_size in [8]:
        for data_percentage in [1.0]:
            group_name = f"freeze-{freeze}_loadcheckpoint-{load_checkpoint}"
            
            for learning_rate in [0.01, 0.001, 0.0001, 0.00001, 0.000001]:
                
                name = f"{group_name}_{learning_rate}_batch_size-{batch_size}_data_percentage-{data_percentage}"
                if os.path.exists(f"{records_dir}/{name}"):
                    file_content = open(f"{records_dir}/{name}", "r").readlines()
                    last_line = file_content[-1]
                    if "wandb: Find logs" in last_line: 
                        continue

                command = f"qsub -v args=' --data_percentage {data_percentage} --batch_size {batch_size} --group_name {group_name} --load_checkpoint {load_checkpoint} --logging True --learning_rate {learning_rate} --freeze {freeze}'  -o {records_dir}/{name} run_scripts/train_prithvi.sh"
                os.system(command)
# ###############################################################


# ###############################################################
# # * Prithvi Pretrained
# ###############################################################
load_checkpoint = True
for freeze in [False]:
    for batch_size in [8]:
        for data_percentage in [1.0]:
            group_name = f"freeze-{freeze}_loadcheckpoint-{load_checkpoint}"
            
            for learning_rate in [0.01, 0.001, 0.0001, 0.00001, 0.000001]:
                
                name = f"{group_name}_{learning_rate}_batch_size-{batch_size}_data_percentage-{data_percentage}"
                if os.path.exists(f"{records_dir}/{name}"):
                    file_content = open(f"{records_dir}/{name}", "r").readlines()
                    last_line = file_content[-1]
                    if "wandb: Find logs" in last_line: 
                        continue

                command = f"qsub -v args=' --data_percentage {data_percentage} --batch_size {batch_size} --group_name {group_name} --load_checkpoint {load_checkpoint} --logging True --learning_rate {learning_rate} --freeze {freeze}'  -o {records_dir}/{name} run_scripts/train_prithvi.sh"
                os.system(command)
# ###############################################################



# ###############################################################
# # * UNet
# ###############################################################
for batch_size in [8]:
    for data_percentage in [1.0]:
        group_name = f"unet"
        
        for learning_rate in [0.01, 0.001, 0.0001, 0.00001, 0.000001]:
            
            name = f"{group_name}_{learning_rate}_batch_size-{batch_size}_data_percentage-{data_percentage}"
            if os.path.exists(f"{records_dir}/{name}"):
                file_content = open(f"{records_dir}/{name}", "r").readlines()
                last_line = file_content[-1]
                if "wandb: Find logs" in last_line: 
                    continue

            command = f"qsub -v args=' --data_percentage {data_percentage} --batch_size {batch_size} --group_name {group_name} --logging True --learning_rate {learning_rate}'  -o {records_dir}/{name} run_scripts/train_unet.sh"
            os.system(command)
###############################################################