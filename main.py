import Word_Guesser as wg
import csv

'''
Syntax for running the algorithm:

wg.test(
        batch_size= ,            Total strings per generation
        str_length=  ,           Length of each string (should match key or leave empty if you pass in a key
         pool= ,                 The total characters which are available for randomization, default: alphabets (Cap and small), numbers and a few others
          key=  ,                If you want to test it with a specific key (See example)
        max_iterations= ,        Safe limit in case the loop takes more iterations than expected, default: 10,000
         crossing = ,            Total number if string from a batch you want to combine each iteration, recommended value: 2
        randomness_multiplier= , * A multiplier for maximum times to randomize per batch
         rand_per_batch= ,       Maximum no of strings you want to mutate each time it randomizes values
          test_no= ,             Just a number for printing in case you are testing in bulk 
          )
          
* The amount of randomization reduces as a string gets closer to the target string
'''

#### EXAMPLES ####

# With a specific string
keys = ['I love pancakes']

key, itr, input_length, batch_size, total_crossing, randomness, randoms_per_batch = wg.test(
            key=keys[0], batch_size=25, max_iterations=5000, crossing=2, randomness_multiplier=5, rand_per_batch=3)
print(f'Total Iterations: {itr}\n\n')


# With randomly generated strings, good if you want to log values or check with different parameters
# Creates and writes values to a .csv file (Make sure you have a data folder, or change the path)
with open('data/word_guess_log.csv', mode='w', newline="",) as file:
    writer = csv.writer(file)
    writer.writerow(["Input Length", "Batch Size", "Total Crossing", "Randomness", "No of random per batch", "key", "Iterations", "Pool"])

    for i in range(20):
        key, itr, input_length, batch_size, total_crossing, randomness, randoms_per_batch = wg.test(
            str_length=10, batch_size=25, max_iterations=5000, crossing=2, randomness_multiplier=5, rand_per_batch=3, test_no=i)

        writer.writerow([input_length, batch_size, total_crossing, randomness, randoms_per_batch, key, itr, 'Sentence'])







