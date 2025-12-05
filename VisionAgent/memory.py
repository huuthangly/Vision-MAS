from queue import Queue

class Memory:
    def __init__(self, window_size: int = 3):
        self.window_size = window_size
        self.history = Queue(maxsize=window_size)

    def add(self, action: str, reasoning: str):
        if self.history.full():
            self.history.get()

        previous_action = {'action': action, 'reasoning': reasoning}
        self.history.put(previous_action)
        
    def get_context(self):
        items = list(self.history.queue)
        if not items:
            return ""
        context = "Recent history of actions and reasonings(oldest to newest):\n"
        for item in items:
            context += (f"- Action: {item['action']} + Reasoning: {item['reasoning']}\n")
        return context

    def is_empty(self):
        return self.history.empty()


