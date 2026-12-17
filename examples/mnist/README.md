# MNIST

Recognises handwritten digits, 0 to 9. The input is an image: 28×28 pixels, each from 0 (background) to 1 (ink).

MNIST is 60,000 training images and 10,000 test images, written by American census workers and high school students. It's too big to keep in this repository, so `make mnist` downloads it the first time (11 MB, 55 MB unpacked) into `examples/mnist/data`.

```bash
make mnist
```

Network:

```bash
  linear   784 -> 128
  relu
  linear   128 -> 10
  101770 parameters
```

Training:

```bash
epoch 1  loss 0.4008  test 93.42%  (937 steps, 1.1s)
epoch 2  loss 0.2105  test 95.02%  (937 steps, 1.1s)
epoch 3  loss 0.1580  test 95.62%  (937 steps, 1.1s)
epoch 4  loss 0.1283  test 96.37%  (937 steps, 1.1s)
epoch 5  loss 0.1081  test 97.07%  (937 steps, 1.1s)
```

Times are from an Apple M4 Max. The program exits with a failure if test accuracy is below 96%.

## The network

```mermaid
flowchart LR
    d["60,000 images<br/>[60000,28,28]"] -- slice --> b["batch<br/>[64,28,28]"] -- reshape --> x["[64,784]"]
    x --> l1["linear 784→128"] --> r["relu"] --> l2["linear 128→10"] --> z["10 logits"]
    z --> ce["cross-entropy loss"]
    lab["labels [64]"] --> ce
```

It's the Iris network with bigger numbers: pixels in place of measurements, and ten digits in place of three species. Cross-entropy works the same way.

## Batches

Iris used every flower on every step. Here that would mean 60,000 images for one small change to the weights. Instead each step uses 64 images. Their gradient is only an estimate of the full one, but it's close enough, and you get 937 steps for the same work.

One pass over the training set is an **epoch**. The images are shuffled before each, so the batches are different every time.

## Views

A batch is made without copying any pixels:

- `tensor_slice` gives 64 rows of the training set, as a tensor which points into the full one.
- `tensor_reshape` gives the same values another shape. `linear` needs each image as a row of 784 numbers.

Both work because values are stored row-major: whole rows are always next to each other in memory. Gradients are shared in the same way, so backprop passes straight through a view.

That's also why the images themselves are shuffled, and not a list of row numbers: after shuffling, every batch is a run of neighbouring rows.

## Speed

Nearly all the time goes on matrix multiplication. Two changes made it 24 times faster:

| Seconds per epoch | Unoptimised (`-O0`) | Optimised (`-O3`) |
| --- | --- | --- |
| Obvious loop order | 26.2 | 6.3 |
| Reordered loops | 10.6 | 1.1 |

The reordered version does the same multiplications. It walks along rows of memory in place of jumping down columns, which lets the compiler work on several numbers at once. See `cpu_matmul` in [`kernels.c`](../../src/kernel/cpu/kernels.c).

## What it gets wrong

At the end the program draws the first test image, and it gets many of them wrong:

```bash
Test image 0 is a 7. The network says 7 (99.9%)
                              
                              
                              
        .::..                 
        +#+##@#########:      
              . .....@@.      
                   .@@.       
                  :@#.        
                 .@#.         
                +@#.          
               #@+            
             :@@:             
            :@@@.             
            .::               

Test image 8 is a 5. The network says 6 (81.7%), and gives 5 14.9%
                              
                              
                 .::+++:#++   
              .#@@@@@@@####   
          :#. .+:+:..         
        .#@.                  
       :@#                    
       @@@#+....  .           
       .+@@@@@@@@@@@#.        
           ..+@@#+#@@+        
             .#@@#@@#:        
               :+#:.          
                              
                              

Test image 247 is a 4. The network says 2 (83.5%), and gives 4 0.5%
                              
                  ##          
                 .@#          
                 #@           
                +@.           
               +@: ::         
              +@+ +@@.        
           :+@@@++@@@+:.      
         :#@@#..#@@@#+:.      
        :@@@:  :@#:           
        #@+.   :+.            
                              
                              
                              

Test image 259 is a 6. The network says 0 (94.8%), and gives 6 5.0%
                              
              :+.             
            #@@:              
           #@+                
          :@+ .::++:::.       
         .@@:+@#+++++#@@:     
         :@@@@+       .@@:    
         :@@+.         .@@    
         :@@           :@#    
          #@#:.       +@#     
           :+#@####+#@+.      
               :::::.         
                              
                              

Test accuracy: 97.07%
```

Some of these are hard for a person too. But the network also has a real weakness: it sees 784 separate numbers, with no idea which pixels are neighbours. A digit moved a few pixels to the side looks completely different to it. The [conv](../conv/README.md) example deals with that.

## The data

- `mnist.c` reads the IDX files: a short header with the shape, then one byte per pixel.
- `download.sh` checks each file's SHA-256, and tries a second mirror if the first fails.
- MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges, made from NIST's original images. [Keras lists its licence](https://keras.io/api/datasets/mnist/) as Creative Commons Attribution-Share Alike 3.0.

## What limits it

The weights are adjusted in the simplest way there is: a small step against the gradient, with the same learning rate for all of them. With more layers that can be very slow to get going. [optimisers](../optimisers/README.md) tries two better ways on a deeper network.
