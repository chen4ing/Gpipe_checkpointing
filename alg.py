import json
import math

def find_checkpoints(GPU_num: int, activation_size:list, batch_num: int):
    # init

    # data_num = layer num + 1 // n+1
    data_num = len(activation_size)
    # Single GPU DP array
    S = [[0 for _ in range(data_num)] for _ in range(data_num)]
    # interval sum
    interval_sum = [[0 for _ in range(data_num)] for _ in range(data_num)]
    # max d_h
    interval_max = [[0 for _ in range(data_num)] for _ in range(data_num)] 
    # sum checkpoints (in reverse order)
    prev_checkpoint_sum = [[0 for _ in range(data_num)] for _ in range(data_num)]
    # record checkpoint
    prev_checkpoint = [[-1 for _ in range(data_num)] for _ in range(data_num)]
    
    for i in range(data_num):
        interval_max[i][i] = activation_size[i]
        interval_sum[i][i] = activation_size[i]
        prev_checkpoint[i][i] = -1
        prev_checkpoint_sum[i][i] = activation_size[i]
    # i = 0, ..., data_num - 1
    for i in range(data_num):
        # i, i+1, ..., data_num - 1
        for j in range(1, data_num - i):
            curr_activation = activation_size[i + j]
            if curr_activation > interval_max[i][i + j - 1]:
                interval_max[i][i + j] = curr_activation
            else:
                interval_max[i][i + j] = interval_max[i][i + j - 1]
            
            interval_sum[i][i + j] = interval_sum[i][i + j - 1] + curr_activation  
    
    # Single GPU calculate only 1 layer
    # S[0][0+1], ..., S[data_num-2][data_num-1]
    for i in range(data_num - 1):
        # checkpoint + gradient buffer
        S[i][i + 1] = (activation_size[i] + activation_size[i + 1]) * batch_num + activation_size[i]
        prev_checkpoint_sum[i][i + 1] = activation_size[i] + activation_size[i + 1]
        prev_checkpoint[i][i + 1] = i + 1
    
    # DP for S
    # j = 2, ..., data_num - 1
    for j in range(2, data_num):
        # i = 0, ..., data_num - j - 1
        for i in range(data_num - j):
            S[i][i + j] = batch_num * activation_size[i]
            # find S[i][i + j]
            # Suppose previous checkpoint is i + j 
            min_memory = interval_sum[i + 1][i + j] + interval_max[i][i + j - 1] + (batch_num - 1) * activation_size[i + j]
            prev_checkpoint[i][i + j] = i + j
            # find checkpoint k in i + 1, ..., i + j - 1 for S[i][i + j]
            for k in range(i + 1, i + j):
                memory_peak = 0
                segment_memory = interval_sum[i + 1][k] + interval_max[i][k - 1] + (batch_num - 1) * prev_checkpoint_sum[k][i + j]
                if segment_memory > S[k][i + j]:
                    memory_peak = segment_memory
                else: 
                    memory_peak = S[k][i + j]
                if memory_peak < min_memory:
                    min_memory = memory_peak
                    prev_checkpoint[i][i + j] = k
                    print("min change")
                #test_checkpoint = [i, k, i + j]
                #cal_memory = single_GPU_memory(activation_size, batch_num, test_checkpoint)
                    
            select_checkpoint = prev_checkpoint[i][i + j]
            prev_checkpoint_sum[i][i + j] = activation_size[i] + prev_checkpoint_sum[select_checkpoint][i + j]
            S[i][i + j] += min_memory
    #### DEBUG #### 
    def segment_checkpoint(prev_checkpoint, start_data, end_data):
        curr_checkpoint = start_data
        ret = []
        while(curr_checkpoint != end_data):
            ret.append(curr_checkpoint)
            curr_checkpoint = prev_checkpoint[curr_checkpoint][end_data]
        ret.append(end_data)
        return ret
    # i = 0, 1, ..., data_num - 2
    for i in range(data_num - 1):
        # j = i + 1, ..., data_num - 1
        for j in range(i + 1, data_num):
            local_checkpoints = segment_checkpoint(prev_checkpoint, i, j)
            cal_memory = single_GPU_memory(activation_size, batch_num, local_checkpoints)
            if cal_memory != S[i][j]:
                print("error")
    #### DEBUG ####
    #### multiple GPU ####
    # T[1], ..., T[GPU_num]
    T = [[0 for _ in range(GPU_num + 2)] for _ in range(data_num)]
    T_next_split_point = [[0 for _ in range(GPU_num + 2)] for _ in range(data_num)]
    
    T[0][1] = S[i][data_num - 1]
    for i in range(1, data_num - 1):
        T[i][1] = S[i][data_num - 1] + 2 * batch_num * activation_size[i]
    
    modified_S = [[0 for _ in range(data_num)] for _ in range(data_num)]
    for i in range(data_num):
        for k in range(i + 1, data_num - 1):
            modified_S[i][k] = S[i][k] + 2 * batch_num * activation_size[k]
            if i != 0:
                modified_S[i][k] += 2 * batch_num * activation_size[i]
    for r in range(2, GPU_num + 1):
        for i in range(data_num):
            local_split_point = -1
            min_cut_memory = math.inf
            for k in range(i + 1, data_num - 1):
                curr_GPU_memory = S[i][k] + 2 * batch_num * activation_size[k]
                # if not first GPU
                if i != 0:
                    curr_GPU_memory += 2 * batch_num * activation_size[i]
                modified_S[i][k] = curr_GPU_memory
                max_GPU_memory = 0
                if T[k][r - 1] > curr_GPU_memory:
                    max_GPU_memory = T[k][r - 1]
                else:
                    max_GPU_memory = curr_GPU_memory
                    
                if min_cut_memory > max_GPU_memory:
                    min_cut_memory = max_GPU_memory
                    local_split_point = k
            
            T_next_split_point[i][r] = local_split_point
            T[i][r] = min_cut_memory
    
    split_points = []
    checkpoints = []
    
    curr_split_point = 0 # d_0
    # curr_GPU_num = i = GPU_num, ..., 2
    for r in range(GPU_num, 1, -1):
        next_split_point = T_next_split_point[curr_split_point][r]
        split_points.append(next_split_point)
        curr_split_point = next_split_point
    
    for i in range(GPU_num):
        start_data = -1
        end_data = -1
        # first GPU
        if i == 0: 
            start_data = 0
            end_data = split_points[i]
        # last GPU
        elif i == GPU_num - 1:
            start_data = split_points[-1]
            end_data = data_num - 1
        else:
            start_data = split_points[i - 1]
            end_data = split_points[i]
        
        curr_checkpoint = start_data
        while(curr_checkpoint != end_data):
            checkpoints.append(curr_checkpoint)
            curr_checkpoint = prev_checkpoint[curr_checkpoint][end_data]
    checkpoints.append(data_num - 1)
    return split_points, checkpoints, T[0][GPU_num]

# no buffer & no parameter
def single_GPU_memory(activation_size: list, batch_num:int, local_checkpoints: list):
    data_num = len(activation_size)
    # interval sum
    interval_sum = [[0 for _ in range(data_num)] for _ in range(data_num)]
    # max d_h
    interval_max = [[0 for _ in range(data_num)] for _ in range(data_num)] 
    
    for i in range(data_num):
        interval_max[i][i] = activation_size[i]
        interval_sum[i][i] = activation_size[i]
    # i = 0, ..., data_num - 1
    for i in range(data_num):
        # i, i+1, ..., data_num - 1
        for j in range(1, data_num - i):
            curr_activation = activation_size[i + j]
            if curr_activation > interval_max[i][i + j - 1]:
                interval_max[i][i + j] = curr_activation
            else:
                interval_max[i][i + j] = interval_max[i][i + j - 1]
            
            interval_sum[i][i + j] = interval_sum[i][i + j - 1] + curr_activation   
    
    # len(local_checkpoints)-1 segments
    # j is the index of local checkpoint list
    # j = len(local_checkpoints)-1, ..., 1
    curr_max = 0
    for j in range(len(local_checkpoints)-1, 0, -1):
        local_sum = 0 
        for k in range(j):
            local_sum += activation_size[local_checkpoints[k]]
        # sum previous checkpoint + 1 to current checkpoint
        test = 0
        for k in range(local_checkpoints[j-1] + 1, local_checkpoints[j] + 1):
            test += activation_size[k]
            local_sum += activation_size[k]
        if test != interval_sum[local_checkpoints[j-1] + 1][local_checkpoints[j]]:
            print("error sum")
        grad_max = 0
        for k in range(local_checkpoints[j-1], local_checkpoints[j]):
            if grad_max < activation_size[k]:
                grad_max = activation_size[k]
        if grad_max != interval_max[local_checkpoints[j-1]][local_checkpoints[j] - 1]:
            print("error max")
        local_sum += grad_max
        if curr_max < local_sum:
            curr_max = local_sum        
    # micro batch checkpoint
    for j in range(len(local_checkpoints)):
        curr_max += (batch_num - 1) * activation_size[local_checkpoints[j]]
    return curr_max
                  
def calculate_max_memory(GPU_num: int, activation_size:list, batch_num: int, checkpoints:list, split_points:list, parameter_size:list):
    GPU_memory = [0 for i in range(GPU_num)]
    for i in range(GPU_num):
        # max segment memory
        curr_max = 0
        # decide each GPU checkpoints
        local_checkpoints = []
        if i == 0:
            local_checkpoints = [j for j in checkpoints if j <= split_points[i]]
        elif i == GPU_num - 1:
            local_checkpoints = [j for j in checkpoints if j >= split_points[i-1]]
        else:
            local_checkpoints = [j for j in checkpoints if (j <= split_points[i]) and (j >= split_points[i-1])]
        
        curr_max = single_GPU_memory(activation_size, batch_num, local_checkpoints)
        # communication buffer
        # if not first GPU
        if i != 0:
            curr_max += 2 * batch_num * activation_size[local_checkpoints[0]]
            
        # if not last GPU
        if i != GPU_num - 1:
            curr_max += 2 * batch_num * activation_size[local_checkpoints[-1]]
        GPU_memory[i] = curr_max
        
        # parameter size
        start = end = -1
        if i == 0:
            start = 1
            end = split_points[i] + 1
        elif i == GPU_num - 1:
            start = split_points[i-1] + 1
            end = len(activation_size)
            # end = n + 1
        else:
            start = split_points[i-1] + 1
            end = split_points[i] + 1
        for j in range(start, end):
            GPU_memory[i] += parameter_size[j]
         
    return GPU_memory



image_size = 224*224*3*4
mini_batch_size = 2048
batch_num = 32
GPU_num = 3
micro_batch_size = (int) (mini_batch_size / batch_num)
activation_size = [image_size * micro_batch_size]
byte_to_mib = 1048576

parameter_size = [-1]
with open ("out", 'r') as f:
    data = json.load(f)
    for key, value in data.items():
        activation_size.append(value["output"])
        parameter_size.append(value["param"])

split_points = []
checkpoints = []
#checkpoints = [0, 4, 8, 9, 12, 16, 17, 20, 28]
#split_points = [8, 16]
result = find_checkpoints(GPU_num, activation_size, batch_num)
split_points = result[0]
checkpoints = result[1]
DP_memory = result[2]
x = calculate_max_memory(GPU_num, activation_size, batch_num, checkpoints, split_points, parameter_size)
print(split_points, checkpoints)
print(x, DP_memory)