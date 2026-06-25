class SentenceBuilder:

    def __init__(self):
        self.words = []

    def add_word(self, word):

        if len(self.words) == 0:

            self.words.append(word)

        elif self.words[-1] != word:

            self.words.append(word)

    def get_sentence(self):

        return " ".join(self.words)

    def clear(self):

        self.words = []