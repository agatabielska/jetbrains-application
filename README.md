# jetbrains-application

Project using skip-grams with negative sampling. Contains implementation for the embedding model and its training (forward pass, calculation of gradient, loss and parameters update). 


### Virtual environment

Python virtual environment is stored in `requirements.txt`.

### Running the code

To run the code, use the following:
`python3 -m scripts.main`.


### Database

The code initially uses small, hardcoded database, which you can see in `src/word2vec/data.py` file, in function tiny_corpus. You can use bigger database, but the runtime is significantly higher. To do so, change line 19 in `scripts/main.py`, from `USE_TEXT8 = False` to `USE_TEXT8 = True`.


### Results

In the file `output.txt` you can see the results for the small database.