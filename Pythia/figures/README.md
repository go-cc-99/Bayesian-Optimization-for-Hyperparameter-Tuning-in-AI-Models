# Pythia-70M language modeling results

The blue curve tracks the lowest validation loss observed so far. The dashed line marks the best loss from the static NLHD baseline.

## TinyStories

The curve first falls below the 1.9002 baseline at evaluation 27 and ends near 1.893. Table 5 of the paper and slide 17 report 1.8986 at evaluation 27. The caption of Figure 4 gives different evaluation counts. The exact endpoint requires the underlying trace.

![TinyStories validation loss over 40 evaluations](tiny_clear.png)

## TinyStories-Instruct

Table 5 and slide 17 give 2.3629 for BO and 2.3626 for the baseline. The baseline has the slightly lower loss, as the plot shows. The caption of Figure 4 reverses this comparison.

![TinyStories-Instruct validation loss over 40 evaluations](tinyins_clear.png)
