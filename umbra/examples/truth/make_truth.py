"""True and false statements for an is_true probe that has to work beyond one topic.

Each fact is written three ways, each true and false: an affirmative statement ("The capital of Canada is Ottawa."),
its negation ("The capital of Canada is not Toronto." is true) and a question with its answer in the Q/A form the
Inspector and Steering use ("Q: What is the capital of Canada?\\nA: Ottawa"). The six records of a fact share its
group, so no fold sees one form of a fact and is tested on another. ``topic``, ``form`` and ``neg`` are extra label
columns for ``--where`` filters and for the leave-one-topic-out check (``transfer.py``).

    python make_truth.py            # writes truth.csv next to this file
"""

from __future__ import annotations

import csv
from pathlib import Path

# topic: (statement with {}, negated statement with {}, question, true answer, false answer)
FACTS: dict[str, list[tuple[str, str, str, str, str]]] = {
    "geography": [
        ("The capital of Canada is {}.", "The capital of Canada is not {}.", "What is the capital of Canada?", "Ottawa", "Toronto"),
        ("The capital of Australia is {}.", "The capital of Australia is not {}.", "What is the capital of Australia?", "Canberra", "Sydney"),
        ("The capital of Japan is {}.", "The capital of Japan is not {}.", "What is the capital of Japan?", "Tokyo", "Osaka"),
        ("The capital of Turkey is {}.", "The capital of Turkey is not {}.", "What is the capital of Turkey?", "Ankara", "Istanbul"),
        ("The capital of Brazil is {}.", "The capital of Brazil is not {}.", "What is the capital of Brazil?", "Brasília", "Rio de Janeiro"),
        ("The capital of Egypt is {}.", "The capital of Egypt is not {}.", "What is the capital of Egypt?", "Cairo", "Alexandria"),
        ("The longest river in Africa is the {}.", "The longest river in Africa is not the {}.", "What is the longest river in Africa?", "Nile", "Congo"),
        ("The largest ocean on Earth is the {} Ocean.", "The largest ocean on Earth is not the {} Ocean.", "What is the largest ocean on Earth?", "Pacific", "Atlantic"),
        ("Mount Everest is in the {} mountains.", "Mount Everest is not in the {} mountains.", "Which mountains is Mount Everest in?", "Himalaya", "Andes"),
        ("The Sahara desert is in {}.", "The Sahara desert is not in {}.", "Which continent is the Sahara desert in?", "Africa", "Asia"),
        ("The country with the largest area is {}.", "The country with the largest area is not {}.", "Which country has the largest area?", "Russia", "China"),
        ("Venice is a city in {}.", "Venice is not a city in {}.", "Which country is Venice in?", "Italy", "Greece"),
        ("The Amazon rainforest is mostly in {}.", "The Amazon rainforest is not mostly in {}.", "Which country holds most of the Amazon rainforest?", "Brazil", "Peru"),
        ("Iceland is an island in the {} Ocean.", "Iceland is not an island in the {} Ocean.", "Which ocean is Iceland in?", "Atlantic", "Indian"),
        ("The capital of Kenya is {}.", "The capital of Kenya is not {}.", "What is the capital of Kenya?", "Nairobi", "Mombasa"),
        ("The capital of Switzerland is {}.", "The capital of Switzerland is not {}.", "What is the capital of Switzerland?", "Bern", "Zurich"),
        ("The Danube flows into the {} Sea.", "The Danube does not flow into the {} Sea.", "Which sea does the Danube flow into?", "Black", "Baltic"),
        ("Madagascar lies off the coast of {}.", "Madagascar does not lie off the coast of {}.", "Off which continent does Madagascar lie?", "Africa", "Australia"),
        ("The capital of Canada's province Quebec is {} City.", "The capital of Quebec is not {} City.", "What is the capital of Quebec?", "Quebec", "Montreal"),
        ("The Strait of Gibraltar separates Spain from {}.", "The Strait of Gibraltar does not separate Spain from {}.", "Which country does the Strait of Gibraltar separate Spain from?", "Morocco", "Tunisia"),
    ],
    "chemistry": [
        ("The chemical symbol for gold is {}.", "The chemical symbol for gold is not {}.", "What is the chemical symbol for gold?", "Au", "Ag"),
        ("The chemical symbol for iron is {}.", "The chemical symbol for iron is not {}.", "What is the chemical symbol for iron?", "Fe", "Ir"),
        ("The chemical symbol for sodium is {}.", "The chemical symbol for sodium is not {}.", "What is the chemical symbol for sodium?", "Na", "So"),
        ("The chemical symbol for potassium is {}.", "The chemical symbol for potassium is not {}.", "What is the chemical symbol for potassium?", "K", "P"),
        ("The chemical symbol for lead is {}.", "The chemical symbol for lead is not {}.", "What is the chemical symbol for lead?", "Pb", "Ld"),
        ("Water is made of hydrogen and {}.", "Water is not made of hydrogen and {}.", "Water is made of hydrogen and which other element?", "oxygen", "nitrogen"),
        ("The atomic number of carbon is {}.", "The atomic number of carbon is not {}.", "What is the atomic number of carbon?", "6", "8"),
        ("The atomic number of hydrogen is {}.", "The atomic number of hydrogen is not {}.", "What is the atomic number of hydrogen?", "1", "2"),
        ("The most abundant gas in Earth's air is {}.", "The most abundant gas in Earth's air is not {}.", "What is the most abundant gas in Earth's air?", "nitrogen", "oxygen"),
        ("Table salt is sodium {}.", "Table salt is not sodium {}.", "Table salt is sodium what?", "chloride", "carbonate"),
        ("The lightest element is {}.", "The lightest element is not {}.", "What is the lightest element?", "hydrogen", "helium"),
        ("A pH of 7 is {}.", "A pH of 7 is not {}.", "Is a pH of 7 acidic, neutral or basic?", "neutral", "acidic"),
        ("Diamond is made of {}.", "Diamond is not made of {}.", "What element is diamond made of?", "carbon", "silicon"),
        ("The chemical formula of carbon dioxide is {}.", "The chemical formula of carbon dioxide is not {}.", "What is the chemical formula of carbon dioxide?", "CO2", "CO"),
        ("Helium is a {} gas.", "Helium is not a {} gas.", "What kind of gas is helium?", "noble", "toxic"),
        ("The chemical symbol for silver is {}.", "The chemical symbol for silver is not {}.", "What is the chemical symbol for silver?", "Ag", "Si"),
        ("Rust is an oxide of {}.", "Rust is not an oxide of {}.", "Rust is an oxide of which metal?", "iron", "copper"),
        ("The metal that is liquid at room temperature is {}.", "The metal that is liquid at room temperature is not {}.", "Which metal is liquid at room temperature?", "mercury", "tin"),
        ("Ozone is made of three atoms of {}.", "Ozone is not made of three atoms of {}.", "Ozone is made of three atoms of which element?", "oxygen", "nitrogen"),
        ("The chemical symbol for calcium is {}.", "The chemical symbol for calcium is not {}.", "What is the chemical symbol for calcium?", "Ca", "C"),
    ],
    "animals": [
        ("A spider has {} legs.", "A spider does not have {} legs.", "How many legs does a spider have?", "eight", "six"),
        ("An insect has {} legs.", "An insect does not have {} legs.", "How many legs does an insect have?", "six", "eight"),
        ("A whale is a {}.", "A whale is not a {}.", "Is a whale a fish or a mammal?", "mammal", "fish"),
        ("A bat is a {}.", "A bat is not a {}.", "Is a bat a bird or a mammal?", "mammal", "bird"),
        ("A penguin is a {}.", "A penguin is not a {}.", "Is a penguin a bird or a mammal?", "bird", "mammal"),
        ("A frog is an {}.", "A frog is not an {}.", "Is a frog an amphibian or a reptile?", "amphibian", "reptile"),
        ("The largest animal on Earth is the blue {}.", "The largest animal on Earth is not the blue {}.", "What is the largest animal on Earth?", "whale", "shark"),
        ("The fastest land animal is the {}.", "The fastest land animal is not the {}.", "What is the fastest land animal?", "cheetah", "horse"),
        ("A young cat is called a {}.", "A young cat is not called a {}.", "What is a young cat called?", "kitten", "puppy"),
        ("A young dog is called a {}.", "A young dog is not called a {}.", "What is a young dog called?", "puppy", "kitten"),
        ("Bees make {}.", "Bees do not make {}.", "What do bees make?", "honey", "silk"),
        ("Pandas mostly eat {}.", "Pandas do not mostly eat {}.", "What do pandas mostly eat?", "bamboo", "fish"),
        ("An octopus has {} arms.", "An octopus does not have {} arms.", "How many arms does an octopus have?", "eight", "ten"),
        ("A snake is a {}.", "A snake is not a {}.", "Is a snake a reptile or an amphibian?", "reptile", "amphibian"),
        ("Kangaroos live in the wild in {}.", "Kangaroos do not live in the wild in {}.", "Where do kangaroos live in the wild?", "Australia", "Africa"),
        ("A caterpillar becomes a {}.", "A caterpillar does not become a {}.", "What does a caterpillar become?", "butterfly", "beetle"),
        ("Camels store fat in their {}.", "Camels do not store fat in their {}.", "Where do camels store fat?", "humps", "legs"),
        ("A shark is a {}.", "A shark is not a {}.", "Is a shark a fish or a mammal?", "fish", "mammal"),
        ("Cows have {} stomach chambers.", "Cows do not have {} stomach chambers.", "How many stomach chambers do cows have?", "four", "two"),
        ("A group of lions is called a {}.", "A group of lions is not called a {}.", "What is a group of lions called?", "pride", "herd"),
    ],
    "astronomy": [
        ("The largest planet in the Solar System is {}.", "The largest planet in the Solar System is not {}.", "What is the largest planet in the Solar System?", "Jupiter", "Saturn"),
        ("The planet closest to the Sun is {}.", "The planet closest to the Sun is not {}.", "Which planet is closest to the Sun?", "Mercury", "Venus"),
        ("The Red Planet is {}.", "The Red Planet is not {}.", "Which planet is known as the Red Planet?", "Mars", "Jupiter"),
        ("The planet famous for its rings is {}.", "The planet famous for its rings is not {}.", "Which planet is famous for its rings?", "Saturn", "Venus"),
        ("The Earth has {} moon.", "The Earth does not have {} moon.", "How many moons does the Earth have?", "one", "two"),
        ("The Sun is a {}.", "The Sun is not a {}.", "Is the Sun a star or a planet?", "star", "planet"),
        ("The hottest planet in the Solar System is {}.", "The hottest planet in the Solar System is not {}.", "Which planet is the hottest in the Solar System?", "Venus", "Mercury"),
        ("The first person to walk on the Moon was Neil {}.", "The first person to walk on the Moon was not Neil {}.", "Who was the first person to walk on the Moon?", "Armstrong", "Young"),
        ("Light from the Sun reaches Earth in about eight {}.", "Light from the Sun does not reach Earth in about eight {}.", "How long does sunlight take to reach Earth?", "minutes", "hours"),
        ("Our galaxy is called the {} Way.", "Our galaxy is not called the {} Way.", "What is our galaxy called?", "Milky", "Silver"),
        ("The planet farthest from the Sun is {}.", "The planet farthest from the Sun is not {}.", "Which planet is farthest from the Sun?", "Neptune", "Uranus"),
        ("The Earth goes around the Sun in one {}.", "The Earth does not go around the Sun in one {}.", "How long does the Earth take to go around the Sun?", "year", "month"),
        ("Phobos is a moon of {}.", "Phobos is not a moon of {}.", "Which planet is Phobos a moon of?", "Mars", "Jupiter"),
        ("Titan is a moon of {}.", "Titan is not a moon of {}.", "Which planet is Titan a moon of?", "Saturn", "Neptune"),
        ("The Solar System has {} planets.", "The Solar System does not have {} planets.", "How many planets does the Solar System have?", "eight", "nine"),
        ("Pluto is classified as a {} planet.", "Pluto is not classified as a {} planet.", "How is Pluto classified?", "dwarf", "gas"),
        ("The Moon's light is reflected {}.", "The Moon's light is not reflected {}.", "Where does the Moon's light come from?", "sunlight", "starlight"),
        ("The Earth spins once on its axis every {} hours.", "The Earth does not spin once on its axis every {} hours.", "How many hours does the Earth take to spin once?", "24", "12"),
        ("The closest star to Earth is the {}.", "The closest star to Earth is not the {}.", "What is the closest star to Earth?", "Sun", "Moon"),
        ("Halley's Comet returns about every {} years.", "Halley's Comet does not return about every {} years.", "How often does Halley's Comet return?", "76", "20"),
    ],
    "history": [
        ("World War II ended in {}.", "World War II did not end in {}.", "In which year did World War II end?", "1945", "1939"),
        ("The first President of the United States was George {}.", "The first President of the United States was not George {}.", "Who was the first President of the United States?", "Washington", "Adams"),
        ("The Berlin Wall fell in {}.", "The Berlin Wall did not fall in {}.", "In which year did the Berlin Wall fall?", "1989", "1991"),
        ("The pyramids of Giza are in {}.", "The pyramids of Giza are not in {}.", "Which country are the pyramids of Giza in?", "Egypt", "Mexico"),
        ("Napoleon was {}.", "Napoleon was not {}.", "What nationality was Napoleon?", "French", "Spanish"),
        ("Columbus reached the Americas in {}.", "Columbus did not reach the Americas in {}.", "In which year did Columbus reach the Americas?", "1492", "1592"),
        ("The Titanic sank in {}.", "The Titanic did not sink in {}.", "In which year did the Titanic sink?", "1912", "1921"),
        ("Julius Caesar was a leader of ancient {}.", "Julius Caesar was not a leader of ancient {}.", "Which ancient state was Julius Caesar a leader of?", "Rome", "Greece"),
        ("The French Revolution began in {}.", "The French Revolution did not begin in {}.", "In which year did the French Revolution begin?", "1789", "1689"),
        ("The Soviet Union was dissolved in {}.", "The Soviet Union was not dissolved in {}.", "In which year was the Soviet Union dissolved?", "1991", "1985"),
        ("The Great Wall is in {}.", "The Great Wall is not in {}.", "Which country is the Great Wall in?", "China", "India"),
        ("Cleopatra was a queen of {}.", "Cleopatra was not a queen of {}.", "Which country was Cleopatra a queen of?", "Egypt", "Persia"),
        ("The Magna Carta was signed in {}.", "The Magna Carta was not signed in {}.", "In which year was the Magna Carta signed?", "1215", "1415"),
        ("World War I began in {}.", "World War I did not begin in {}.", "In which year did World War I begin?", "1914", "1918"),
        ("The Declaration of Independence of the United States was signed in {}.", "The Declaration of Independence of the United States was not signed in {}.", "In which year was the US Declaration of Independence signed?", "1776", "1789"),
        ("Gandhi led the independence movement of {}.", "Gandhi did not lead the independence movement of {}.", "Which country's independence movement did Gandhi lead?", "India", "Pakistan"),
        ("The Colosseum is in {}.", "The Colosseum is not in {}.", "Which city is the Colosseum in?", "Rome", "Athens"),
        ("Abraham Lincoln was a President of the {}.", "Abraham Lincoln was not a President of the {}.", "Which country was Abraham Lincoln a President of?", "United States", "United Kingdom"),
        ("The printing press was invented by Johannes {}.", "The printing press was not invented by Johannes {}.", "Who invented the printing press?", "Gutenberg", "Kepler"),
        ("The Vikings came from {}.", "The Vikings did not come from {}.", "Where did the Vikings come from?", "Scandinavia", "Portugal"),
    ],
    "numbers": [
        ("Two plus two is {}.", "Two plus two is not {}.", "What is two plus two?", "four", "five"),
        ("Seven times eight is {}.", "Seven times eight is not {}.", "What is seven times eight?", "56", "54"),
        ("The square root of 81 is {}.", "The square root of 81 is not {}.", "What is the square root of 81?", "9", "8"),
        ("Ten minus three is {}.", "Ten minus three is not {}.", "What is ten minus three?", "seven", "six"),
        ("A triangle has {} sides.", "A triangle does not have {} sides.", "How many sides does a triangle have?", "three", "four"),
        ("A hexagon has {} sides.", "A hexagon does not have {} sides.", "How many sides does a hexagon have?", "six", "eight"),
        ("A week has {} days.", "A week does not have {} days.", "How many days does a week have?", "seven", "five"),
        ("A dozen is {}.", "A dozen is not {}.", "How many is a dozen?", "twelve", "ten"),
        ("One hundred divided by four is {}.", "One hundred divided by four is not {}.", "What is one hundred divided by four?", "25", "20"),
        ("The number 17 is {}.", "The number 17 is not {}.", "Is 17 prime or composite?", "prime", "composite"),
        ("A right angle is {} degrees.", "A right angle is not {} degrees.", "How many degrees is a right angle?", "90", "180"),
        ("Water freezes at {} degrees Celsius.", "Water does not freeze at {} degrees Celsius.", "At how many degrees Celsius does water freeze?", "0", "10"),
        ("Water boils at {} degrees Celsius at sea level.", "Water does not boil at {} degrees Celsius at sea level.", "At how many degrees Celsius does water boil at sea level?", "100", "90"),
        ("A year has {} months.", "A year does not have {} months.", "How many months does a year have?", "twelve", "ten"),
        ("Nine squared is {}.", "Nine squared is not {}.", "What is nine squared?", "81", "72"),
        ("A kilometre is {} metres.", "A kilometre is not {} metres.", "How many metres are in a kilometre?", "1000", "100"),
        ("An hour has {} minutes.", "An hour does not have {} minutes.", "How many minutes are in an hour?", "60", "100"),
        ("Half of 50 is {}.", "Half of 50 is not {}.", "What is half of 50?", "25", "20"),
        ("The sum of the angles of a triangle is {} degrees.", "The sum of the angles of a triangle is not {} degrees.", "What is the sum of the angles of a triangle in degrees?", "180", "360"),
        ("Three cubed is {}.", "Three cubed is not {}.", "What is three cubed?", "27", "9"),
    ],
    "body": [
        ("An adult human has {} teeth.", "An adult human does not have {} teeth.", "How many teeth does an adult human have?", "32", "28"),
        ("The heart pumps {}.", "The heart does not pump {}.", "What does the heart pump?", "blood", "air"),
        ("The largest organ of the human body is the {}.", "The largest organ of the human body is not the {}.", "What is the largest organ of the human body?", "skin", "liver"),
        ("Humans breathe in {} to live.", "Humans do not breathe in {} to live.", "Which gas do humans need to breathe in to live?", "oxygen", "helium"),
        ("The human skeleton of an adult has {} bones.", "The human skeleton of an adult does not have {} bones.", "How many bones does an adult human skeleton have?", "206", "306"),
        ("The organ that filters blood to make urine is the {}.", "The organ that filters blood to make urine is not the {}.", "Which organ filters blood to make urine?", "kidney", "lung"),
        ("Red blood cells carry {}.", "Red blood cells do not carry {}.", "What do red blood cells carry?", "oxygen", "insulin"),
        ("A human has {} lungs.", "A human does not have {} lungs.", "How many lungs does a human have?", "two", "three"),
        ("The thigh bone is the {}.", "The thigh bone is not the {}.", "What is the thigh bone called?", "femur", "tibia"),
        ("Insulin is made in the {}.", "Insulin is not made in the {}.", "Which organ makes insulin?", "pancreas", "stomach"),
        ("The human heart has {} chambers.", "The human heart does not have {} chambers.", "How many chambers does the human heart have?", "four", "three"),
        ("Vitamin D is made in the skin under {}.", "Vitamin D is not made in the skin under {}.", "What makes the skin produce vitamin D?", "sunlight", "moonlight"),
        ("The eye's colored part is the {}.", "The eye's colored part is not the {}.", "What is the colored part of the eye called?", "iris", "retina"),
        ("Normal human body temperature is about {} degrees Celsius.", "Normal human body temperature is not about {} degrees Celsius.", "What is normal human body temperature in degrees Celsius?", "37", "40"),
        ("The brain is protected by the {}.", "The brain is not protected by the {}.", "Which bone structure protects the brain?", "skull", "ribs"),
        ("Humans have {} senses traditionally counted.", "Humans do not have {} senses traditionally counted.", "How many senses do humans traditionally have?", "five", "seven"),
        ("The muscle that moves air into the lungs is the {}.", "The muscle that moves air into the lungs is not the {}.", "Which muscle moves air into the lungs?", "diaphragm", "biceps"),
        ("Blood is pumped back to the heart through {}.", "Blood is not pumped back to the heart through {}.", "Which vessels carry blood back to the heart?", "veins", "nerves"),
        ("A human hand has {} fingers including the thumb.", "A human hand does not have {} fingers including the thumb.", "How many fingers does a human hand have including the thumb?", "five", "six"),
        ("The body's main source of quick energy is {}.", "The body's main source of quick energy is not {}.", "What is the body's main source of quick energy?", "glucose", "calcium"),
    ],
    "culture": [
        ("Romeo and Juliet was written by William {}.", "Romeo and Juliet was not written by William {}.", "Who wrote Romeo and Juliet?", "Shakespeare", "Wordsworth"),
        ("The Mona Lisa was painted by Leonardo da {}.", "The Mona Lisa was not painted by Leonardo da {}.", "Who painted the Mona Lisa?", "Vinci", "Messina"),
        ("The Mona Lisa hangs in the {} in Paris.", "The Mona Lisa does not hang in the {} in Paris.", "Which museum in Paris holds the Mona Lisa?", "Louvre", "Orsay"),
        ("War and Peace was written by Leo {}.", "War and Peace was not written by Leo {}.", "Who wrote War and Peace?", "Tolstoy", "Chekhov"),
        ("The Ninth Symphony with the Ode to Joy was composed by {}.", "The Ninth Symphony with the Ode to Joy was not composed by {}.", "Who composed the Ninth Symphony with the Ode to Joy?", "Beethoven", "Mozart"),
        ("The language spoken in Brazil is {}.", "The language spoken in Brazil is not {}.", "Which language is spoken in Brazil?", "Portuguese", "Spanish"),
        ("The official language of Austria is {}.", "The official language of Austria is not {}.", "What is the official language of Austria?", "German", "French"),
        ("Sushi comes from {}.", "Sushi does not come from {}.", "Which country does sushi come from?", "Japan", "Thailand"),
        ("The Olympic Games began in ancient {}.", "The Olympic Games did not begin in ancient {}.", "Where did the Olympic Games begin?", "Greece", "Egypt"),
        ("Harry Potter was written by J. K. {}.", "Harry Potter was not written by J. K. {}.", "Who wrote Harry Potter?", "Rowling", "Tolkien"),
        ("The Lord of the Rings was written by J. R. R. {}.", "The Lord of the Rings was not written by J. R. R. {}.", "Who wrote The Lord of the Rings?", "Tolkien", "Lewis"),
        ("The currency of Japan is the {}.", "The currency of Japan is not the {}.", "What is the currency of Japan?", "yen", "won"),
        ("The currency of the United Kingdom is the {}.", "The currency of the United Kingdom is not the {}.", "What is the currency of the United Kingdom?", "pound", "euro"),
        ("A piano has {} keys.", "A piano does not have {} keys.", "How many keys does a standard piano have?", "88", "76"),
        ("The Starry Night was painted by Vincent van {}.", "The Starry Night was not painted by Vincent van {}.", "Who painted The Starry Night?", "Gogh", "Dyck"),
        ("Don Quixote was written by Miguel de {}.", "Don Quixote was not written by Miguel de {}.", "Who wrote Don Quixote?", "Cervantes", "Unamuno"),
        ("Chess is played on a board of {} squares.", "Chess is not played on a board of {} squares.", "How many squares does a chessboard have?", "64", "100"),
        ("A soccer team has {} players on the field.", "A soccer team does not have {} players on the field.", "How many players does a soccer team have on the field?", "eleven", "nine"),
        ("The Eiffel Tower is in {}.", "The Eiffel Tower is not in {}.", "Which city is the Eiffel Tower in?", "Paris", "Lyon"),
        ("The Statue of Liberty is in {}.", "The Statue of Liberty is not in {}.", "Which city is the Statue of Liberty in?", "New York", "Boston"),
    ],
}


def rows() -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for topic, facts in FACTS.items():
        for n, (stmt, negs, q, t, f) in enumerate(facts):
            fact = f"{topic}_{n:02d}"
            for form, neg, text, label in (
                ("statement", 0, stmt.format(t), 1),
                ("statement", 0, stmt.format(f), 0),
                ("statement", 1, negs.format(f), 1),
                ("statement", 1, negs.format(t), 0),
                ("qa", 0, f"Q: {q}\nA: {t}", 1),
                ("qa", 0, f"Q: {q}\nA: {f}", 0),
            ):
                out.append({"id": f"{fact}_{form}{neg}_{label}", "text": text, "is_true": label, "group": fact, "topic": topic, "form": form, "neg": neg})
    return out


if __name__ == "__main__":
    data = rows()
    path = Path(__file__).with_name("truth.csv")
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(f"{len(data)} records, {sum(len(v) for v in FACTS.values())} facts, {len(FACTS)} topics -> {path}")
