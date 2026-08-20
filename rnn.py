class RNN:
    def __init__(self):
        pass

    def __call__(self, word, hidden_state):
        # Simple placeholder implementation returning the input word as a prediction
        return word, hidden_state

my_rnn = RNN()
hidden_state = [0, 0, 0, 0]

sentence = ['I', 'love', 'recurrent', 'neural']

for word in sentence:
    prediction, hidden_state = my_rnn(word, hidden_state)

next_word_prediction = prediction

print(next_word_prediction)