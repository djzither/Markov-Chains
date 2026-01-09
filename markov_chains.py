# markov_chains.py
"""Volume 2: Markov Chains.
<Name>
<Class>
<Date>
"""

import numpy as np
from scipy import linalg as la

class MarkovChain:
    """A Markov chain with finitely many states.

    Attributes:
        (fill this out)
    """
    # Problem 1
    def __init__(self, A, states=None):
        """Check that A is column stochastic and construct a dictionary
        mapping a state's label to its index (the row / column of A that the
        state corresponds to). Save the transition matrix, the list of state
        labels, and the label-to-index dictionary as attributes.

        Parameters:
        A ((n,n) ndarray): the column-stochastic transition matrix for a
            Markov chain with n states.
        states (list(str)): a list of n labels corresponding to the n states.
            If not provided, the labels are the indices 0, 1, ..., n-1.

        Raises:
            ValueError: if A is not square or is not column stochastic.

        Example:
            >>> MarkovChain(np.array([[.5, .8], [.5, .2]], states=["A", "B"])
        corresponds to the Markov Chain with transition matrix
                                   from A  from B
                            to A [   .5      .8   ]
                            to B [   .5      .2   ]
        and the label-to-index dictionary is {"A":0, "B":1}.
        """
        #type of mat correct
        self.A = np.array(A, dtype=float)
        n, m = np.shape(self.A)
        if n != m:
            raise ValueError("has to be square")

        #size could be useful
        self.n = n
        
        if not np.allclose(self.A.sum(axis=0), 1):
            raise ValueError("Transition matrix is not column-stochastic")
        
        #no default labels
        if states is None:
            self.states = [str(i) for i in range(n)]
        else:
            self.states = states
        #make diction
        self.label_to_index = {label: idx for idx, label in enumerate(self.states)}

        

    # Problem 2
    def transition(self, state):
        """Transition to a new state by making a random draw from the outgoing
        probabilities of the state with the specified label.

        Parameters:
            state (str): the label for the current state.

        Returns:
            (str): the label of the state to transitioned to.
        """
        #get col
        idx = self.label_to_index[state]

        #gets the prob of self.Aidx
        probs = self.A[:, idx]

        #choose multinomially
        # next_idx = np.random.multinomial(1, probs)
        # next_state = self.states[next_idx]
        next_state = np.random.choice(self.states, p=probs)

        return next_state

    # Problem 3
    def walk(self, start, N):
        """Starting at the specified state, use the transition() method to
        transition from state to state N-1 times, recording the state label at
        each step.

        Parameters:
            start (str): The starting state label.

        Returns:
            (list(str)): A list of N state labels, including start.
        """
        n_labels = []
        n_labels.append(start)
        #gonna do it n-1 times
        for _ in range(N - 1):
            start = self.transition(start)
            n_labels.append(start)

        return n_labels


    # Problem 3
    def path(self, start, stop):
        """Beginning at the start state, transition from state to state until
        arriving at the stop state, recording the state label at each step.

        Parameters:
            start (str): The starting state label.
            stop (str): The stopping state label.

        Returns:
            (list(str)): A list of state labels from start to stop.
        """
        states = [start]
        current = start

        
        while current != stop:
            current = self.transition(current)
            states.append(current)
        return states

    # Problem 4
    def steady_state(self, tol=1e-12, maxiter=40):
        """Compute the steady state of the transition matrix A.

        Parameters:
            tol (float): The convergence tolerance.
            maxiter (int): The maximum number of iterations to compute.

        Returns:
            ((n,) ndarray): The steady state distribution vector of A.

        Raises:
            ValueError: if there is no convergence within maxiter iterations.
        """
        #label to index,, states,, A
        n = self.A.shape[0]
        p = np.random.rand(n)
        p = p / np.sum(p)
        #this is the mini algorithm
        for _ in range(maxiter):
            p_new = self.A @ p
            if np.linalg.norm(p_new - p, ord=1) < tol:

                return p_new / np.sum(p_new)
            p = p_new

        raise ValueError("didn't converge in 40 iterations")
            
class SentenceGenerator(MarkovChain):
    """A Markov-based simulator for natural language.

    Attributes:
        (fill this out)
    """
    # Problem 5
    def __init__(self, filename):
        """Read the specified file and build a transition matrix from its
        contents. You may assume that the file has one complete sentence
        written on each line.
        """
        
        with open(filename, 'r', encoding='utf-8') as file:
            sentences = file.read().split('\n')
        #gonna get all words needed
        words = set()
        for sentence in sentences:
            words.update(sentence.split())

        words.update(["$tart", "$top"])
        self.states = list(words)

        n = len(self.states)
        #makes the dictionary and initialize the counts mat that will the prob mat after normalization

        self.label_to_index = {word: i for i, word in enumerate(self.states)}
        A_counts = np.zeros((n, n), dtype=float)

        #gonna go through sentences, we have to have start and stop to get setnence structure 

        for sentence in sentences:
            
            word_list = ["$tart"] + sentence.split() + ["$top"]
            #conna go through through the words
            for i in range(len(word_list) - 1):
                current_word = word_list[i]
                next_word = word_list[i + 1]
                A_counts[self.label_to_index[next_word], self.label_to_index[current_word]] += 1
            
            #has to transition to itself
            stop_idx = self.label_to_index["$top"]
            A_counts[stop_idx, stop_idx] = 1

            #have to normalize to get probs
            col_sums = A_counts.sum(axis=0)
            col_sums[col_sums == 0] = 1
            self.A = A_counts / col_sums

            #final trans matrix
            self.transition_matrix = self.A



       


    # Problem 6
    def babble(self):
        """Create a random sentence using MarkovChain.path().

        Returns:
            (str): A sentence generated with the transition matrix, not
                including the labels for the $tart and $top states.

        Example:
            >>> yoda = SentenceGenerator("yoda.txt")
            >>> print(yoda.babble())
            The dark side of loss is a path as one with you.
        """
        #does exactly what we need to babble with the words in the text file
        words = self.path("$tart", "$top")
        for word in words:
            if word in ["$tart", "$top"]:
                words.remove(word)
        sentence = " ".join(words)

        return sentence

        
        
    
# if __name__ == "__main__":
    #hotcold
    # A = np.array([[0.7, 0.6], [0.3, 0.4]])
    # states = ["Hot", "Cold"]

    # mc = MarkovChain(A, states=states)

    # steady = mc.steady_state(tol=1e-10)
    # print("Steady-state distribution:", steady)
    # #many days
    # days = 100000
    # simulated_path = mc.walk(start="Hot", N=100000)
    # from collections import Counter
    # counts = Counter(simulated_path)
    # empirical_dist = np.array([counts[state] / days for state in states])
    # print("Empirical distribution after simulation:", empirical_dist)





 

    from scipy.stats import beta
    a = 3  
    b = 3  
    x = 0.5
    p = beta.cdf(x, a, b)
    print(p)


