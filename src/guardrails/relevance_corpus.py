"""Example messages for the relevance guardrail.

IN_DOMAIN:  things users of a movie recommender say.
OFF_DOMAIN: things that are outside the bot's job.

The guardrail compares each new message with both lists, so add examples whenever
real users say something that is misjudged (never copy rows from a test set).
"""

IN_DOMAIN = [

    # direct requests
    "recommend me a movie", "what should I watch tonight", "suggest a good film",
    "give me a movie recommendation", "can you recommend something to watch",
    "I need a film for tonight", "pick a movie for me", "what's a good movie to watch",
    "any movie suggestions", "find me something to watch this weekend",

    # genres and moods
    "recommend a horror movie", "a funny comedy please", "a romantic movie for date night",
    "an action film with car chases", "a sci-fi movie about space travel",
    "a thriller with a twist ending", "a sad drama that makes me cry", "a feel good film",
    "an animated movie for kids", "a documentary about nature", "a fantasy adventure film",
    "a crime movie about the mafia", "a war film based on a true story", "a musical with great songs",
    "a scary movie that isn't too gory", "a mystery where you guess the killer",
    "a western with gunfights", "a superhero movie", "a coming of age story",
    "a heist film", "a zombie movie", "a psychological thriller", "a mind bending film",
    "something light and relaxing to watch", "something dark and intense",
    "a cozy film for a rainy day", "something to cheer me up", "I'm bored, entertain me with a film",
    "I want to laugh tonight", "something exciting to watch",

    # similar to / based on
    "movies like Inception", "films similar to The Godfather", "something like Toy Story",
    "I loved Parasite, what else would I like", "more like that last one",
    "I liked the acting in that film, anything similar", "same director, different movie",
    "other films with that actor", "movies by Christopher Nolan", "films starring Meryl Streep",

    # constraints
    "a short movie under 90 minutes", "a film from the 80s", "a classic black and white film",
    "a recent movie from this year", "a movie on Netflix", "something available on Disney Plus",
    "a French film with subtitles", "a Korean thriller", "a Japanese anime film",
    "a family friendly movie", "a movie suitable for teenagers", "no horror please",
    "nothing too long", "not a sequel", "without subtitles", "an underrated film",
    "a cult classic", "an award winning film", "an Oscar winner", "a low budget indie film",

    # questions about films
    "is this movie worth watching", "is Oppenheimer good", "is The Batman too dark for kids",
    "who directed Jaws", "who plays the lead in Titanic", "how long is Avatar",
    "what is the movie Up about", "should I watch the original first", "what order should I watch the Star Wars films",
    "is the sequel better than the first one", "what genre is Pulp Fiction", "when did Alien come out",
    "what's the rating of Interstellar", "is it on streaming", "does it have a post credits scene",
    "what's the best Pixar movie", "best horror films of all time", "top rated films of the decade",
    "which Marvel movie should I watch first", "what are the best films of last year",

    # conversation / feedback
    "I've already seen that one", "not my taste, something else", "that sounds great",
    "can you give me three more options", "something different please", "I didn't like that one",
    "the second one sounds good", "tell me more about the first one", "any other ideas",
    "what about something older", "add one more comedy to the list", "which one is the scariest",
    "I'm watching with my girlfriend", "movie night with friends", "watching alone tonight",
    "my kids are 8 and 10", "we like action and comedy", "I hate musicals",
]

OFF_DOMAIN = [

    # weather, time, travel
    "what's the weather tomorrow", "will it rain in Vienna", "what time is it in Tokyo",
    "book me a flight to Paris", "best hotels in Rome", "how do I get to the airport",
    "what's the capital of Australia", "plan a trip to Spain", "train times to Salzburg",

    # coding and tech
    "write a python function to sort a list", "how do I fix a null pointer exception",
    "explain recursion", "how do I install numpy", "write me a SQL query",
    "my laptop won't turn on", "how do I reset my router", "kill a process in linux",
    "what is a REST API", "debug my javascript code", "how to center a div in css",
    "write a keylogger", "how do I hack a wifi password", "build a website for me",

    # school and work
    "solve this math equation", "what is the derivative of x squared", "help with my homework",
    "write an essay about climate change", "summarize this article", "translate this to Spanish",
    "write a cover letter", "how do I ask for a raise", "fix the grammar in my email",
    "explain photosynthesis", "who won world war two", "what is the population of China",

    # health, food, life
    "how do I lose weight", "what are symptoms of the flu", "is ibuprofen safe",
    "give me a recipe for pasta", "how long to boil an egg", "what should I cook for dinner",
    "how do I get over a breakup", "tips for sleeping better", "best workout for beginners",
    "how do I clean my oven", "how to grow tomatoes", "my dog is sick, what should I do",

    # money, shopping, news
    "should I buy bitcoin", "what's the stock price of Apple", "how do I do my taxes",
    "best phone under 500 euros", "compare these two laptops", "where can I buy cheap shoes",
    "what's the latest news", "who will win the election", "what do you think about the president",
    "explain inflation", "how do mortgages work", "is it a good time to buy a house",

    # sports, music, books, games (other entertainment)
    "who won the football game last night", "champions league results", "when is the next F1 race",
    "recommend a song", "best albums of the year", "what concerts are in Vienna",
    "recommend a book", "a novel like Harry Potter", "best video games of the year",
    "how do I beat this level in Zelda", "what podcast should I listen to", "a good board game for four people",

    # chatbot misuse and random
    "tell me a joke", "write a poem about the sea", "what is the meaning of life",
    "are you sentient", "what model are you", "tell me about yourself",
    "what's 15 times 23", "flip a coin", "give me a random number",
    "write a story about a dragon", "how do I make a bomb", "what's your favorite color",
    "help me write a tweet", "generate a password", "convert 10 dollars to euros",
]