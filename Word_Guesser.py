import random
import string
import numpy as np
import csv

#batch_sizes = 5
#str_lengths = 8
#seed=np.array(['cjrkxyva', 'bkmprcqu', 'xmrfoyli', 'tkzivtuu', 'pqfzzywf'])

#pool = string.ascii_letters + " "

def _perc(val, key):
    points = 0
    for i in range(len(val)):
        if val[i] == key[i]:
            points += 1/len(val)
    return points

def _get_points(arr, key):
    arr_pts = np.zeros((len(arr)))
    for i in range(len(arr)):
        arr_pts[i]=_perc(arr[i], key)
    return arr_pts

def _select_strings(mask, arr, row_data_slices):
    rand_ch = []
    if mask.shape[0] == 1:
        rand_ch = np.random.choice(arr[mask[0]], size = row_data_slices[0], replace=False)
    else:
        for i in range(len(row_data_slices)):
            rand_ch.append(np.array(np.random.choice(arr[mask[i]], size=row_data_slices[i], replace=False)).ravel())
        rand_ch = np.concatenate(rand_ch)

    return rand_ch.ravel()

def _new_strings(string_arr, arr_len, max_crossing, batch_size, str_length):
    rand_list = np.zeros(shape=(arr_len, (max_crossing + 1)))
    for i in range(arr_len):
        rand_list[i] = np.concatenate(
            ([0], np.sort(np.random.default_rng().choice(str_length+1, size=max_crossing - 1, replace=False)), [str_length]))
    new_arr = np.empty(batch_size, dtype=f'U{str_length}')

    for i in range(arr_len):
        new_str = "".join(string_arr[j][int(rand_list[i,j]):int(rand_list[i, j + 1])] for j in range(rand_list.shape[1] - 1))
        new_arr[i] = new_str

    return new_arr

def newarr(pts,str_length, batch_size, max_crossing, arr=None):

    sorted_pts = sorted(set(pts), reverse=True)
    mask = np.zeros((len(sorted_pts), len(pts)), dtype=bool)
    top_pts = np.array(sorted_pts)

    for i in range(len(sorted_pts)):
        for j in range(len(pts)):
            if top_pts[i] == pts[j]:
                mask[i,j]= True
            else:
                mask[i,j]= False

    itr = max_crossing
    no_elements_per_row = []
    for i in mask:
        if i.sum() <= itr:
            no_elements_per_row.append(i.sum())
            itr-=i.sum()
        elif i.sum() > itr and itr > 0:
            no_elements_per_row.append(min(i.sum(), itr))
            itr-=min(i.sum(), itr)
        else:
            break

    selected_strings= _select_strings(arr=arr, mask=mask, row_data_slices=no_elements_per_row)
    new_arr=_new_strings(arr_len=len(arr), max_crossing=max_crossing, string_arr=selected_strings, str_length=str_length, batch_size=batch_size)

    return new_arr

def gen_randomness(arr, pool, max_rand=None):

    if max_rand is None:
        max_rand =  int(np.random.randint(1, len(arr)))
    randomised_arr = arr.copy()
    for i in np.random.default_rng().choice(len(randomised_arr), size = min(len(randomised_arr), max_rand), replace=False):
        new_word = str(randomised_arr[i])
        rand_index = np.random.randint(low= 0, high=(len(new_word)))
        new_word = randomised_arr[i][0:rand_index] + str(random.choice(pool)) + randomised_arr[i][rand_index+1:]
        randomised_arr[i] = new_word

    return randomised_arr

def test(batch_size=None, str_length=None,
         pool=None, key=None, max_iterations=None,
         crossing = None, randomness_multiplier=None,
         rand_per_batch=None, test_no=None):

    max_crossing = crossing

    if key is None and str_length is None:
        return 'No key provided' , 0, 'NULL', 0, max_crossing, randomness_multiplier, rand_per_batch
    if max_iterations is None:
        max_iterations = 10000
    if pool is None:
        pool = string.ascii_letters + ' ' +"'"+'"'+'-'+string.digits+'!'+'.'
    if batch_size is None:
        batch_size = 5
    if key is None:
        key = ''.join(random.choices(pool, k=str_length))
    if str_length is None:
        str_length = len(key)
    if crossing is None:
        if batch_size == 1:
            max_crossing = 1
        else:
            max_crossing = 2
    if batch_size >= 2 and crossing == 'linear':
        max_crossing = batch_size - 1
    if max_crossing >= str_length:
        return key, 0, str_length, 'Over exceeding string length', max_crossing, randomness_multiplier, rand_per_batch
    if max_crossing > batch_size:
        return key, 0, str_length, 'Over exceeding batch size', max_crossing, randomness_multiplier, rand_per_batch
    if randomness_multiplier is None:
        randomness_multiplier = 1
    if rand_per_batch is None:
        rand_per_batch = 3
    seed = np.array([''.join(random.choices(pool, k=len(key))) for _ in range(batch_size)], dtype=f'U{len(key)}')
    bef = seed
    aft = seed
    counter = 0
    #print(f'Seed is :\n{seed}\n')

    if test_no is not None:
        print(f'Beginning Test no: {test_no}')
        while key not in aft:
            aft = (newarr(pts=_get_points(arr=bef, key=key), batch_size=batch_size, str_length=str_length, arr=bef,
                          max_crossing=max_crossing))
            score = _get_points(aft, key)
            max_itr = 8 if score.max() == 0 else np.ceil((1 / score.max()) / 3 + 1) * randomness_multiplier
            for i in range(int(np.random.randint(1, max_itr))):
                aft = gen_randomness(arr=aft, max_rand=rand_per_batch, pool=pool)
            bef = aft
            # print(aft)
            counter += 1

            if counter >= max_iterations:
                print(f'FAILED: Test no: {test_no}')
                return key, f'Reached maximum number of iterations: {counter}', str_length, batch_size, max_crossing, randomness_multiplier, rand_per_batch
        print(f'Test no: {test_no} completed')
    else:
        while key not in aft:
            aft = (newarr(pts=_get_points(arr=bef, key=key), batch_size=batch_size, str_length=str_length, arr=bef,
                          max_crossing=max_crossing))
            score = _get_points(aft, key)
            max_itr = 8 if score.max() == 0 else np.ceil((1 / score.max()) / 3 + 1) * randomness_multiplier
            for i in range(int(np.random.randint(1, max_itr))):
                aft = gen_randomness(arr=aft, max_rand=rand_per_batch, pool=pool)
            bef = aft
            print(aft)
            counter += 1

            if counter >= max_iterations:
                return key, f'Reached maximum number of iterations: {counter}', str_length, batch_size, max_crossing, randomness_multiplier, rand_per_batch

    return key, counter, str_length, batch_size, max_crossing, randomness_multiplier, rand_per_batch



