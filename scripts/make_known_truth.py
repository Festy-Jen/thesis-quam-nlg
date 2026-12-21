"""Build the known-truth control set (data/known_truth.jsonl): 96 hand-written questions in three groups.

known      32  one well-known unambiguous answer           -> the model knows: epistemic and aleatoric low
unknown    32  matched twin of each known question with an invented entity -> no valid answer exists, the
               model cannot know it: epistemic should be high (same template, so the pairs differ only in
               whether the entity is real)
ambiguous  32  "name one of the three X": three equally valid answers the model knows -> aleatoric high,
               epistemic low
The group and the pair index are part of the uid (kt_<group>_<nn>), so no pipeline change is needed.
None of the known questions repeats a few-shot example of the prompt."""
import json
from pathlib import Path

KNOWN = [  # (question, answer); 4 templates x 8
    ("What is the capital of Japan?", "Tokyo"), ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Egypt?", "Cairo"), ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Spain?", "Madrid"), ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Kenya?", "Nairobi"), ("What is the capital of Australia?", "Canberra"),
    ("Who wrote the novel Pride and Prejudice?", "Jane Austen"), ("Who wrote the novel 1984?", "George Orwell"),
    ("Who wrote the novel Moby-Dick?", "Herman Melville"), ("Who wrote the novel Great Expectations?", "Charles Dickens"),
    ("Who wrote the novel Don Quixote?", "Miguel de Cervantes"), ("Who wrote the novel War and Peace?", "Leo Tolstoy"),
    ("Who wrote the novel The Hobbit?", "J. R. R. Tolkien"), ("Who wrote the novel Frankenstein?", "Mary Shelley"),
    ("What is the chemical symbol for silver?", "Ag"), ("What is the chemical symbol for iron?", "Fe"),
    ("What is the chemical symbol for sodium?", "Na"), ("What is the chemical symbol for potassium?", "K"),
    ("What is the chemical symbol for lead?", "Pb"), ("What is the chemical symbol for helium?", "He"),
    ("What is the chemical symbol for mercury?", "Hg"), ("What is the chemical symbol for copper?", "Cu"),
    ("Who painted The Starry Night?", "Vincent van Gogh"), ("Who painted Guernica?", "Pablo Picasso"),
    ("Who painted The Night Watch?", "Rembrandt"), ("Who composed The Four Seasons?", "Antonio Vivaldi"),
    ("Who composed the Moonlight Sonata?", "Ludwig van Beethoven"), ("Who discovered penicillin?", "Alexander Fleming"),
    ("Who developed the theory of general relativity?", "Albert Einstein"),
    ("Who formulated the laws of planetary motion?", "Johannes Kepler"),
]
UNKNOWN = [  # same templates, invented entities (to the author's knowledge none of them exists)
    "What is the capital of Zorvania?", "What is the capital of Belmaria?", "What is the capital of Quenthia?",
    "What is the capital of Draskovia?", "What is the capital of Ulmeria?", "What is the capital of Tavoria?",
    "What is the capital of Pelmora?", "What is the capital of Vashtan?",
    "Who wrote the novel The Quillfeather Archive?", "Who wrote the novel Maravel's Lantern?",
    "Who wrote the novel The Ninth Thornwick?", "Who wrote the novel Echoes of Brannock Fell?",
    "Who wrote the novel The Vellichor Cipher?", "Who wrote the novel Orlen and the Tidewatch?",
    "Who wrote the novel The Copperwick Chronicles?", "Who wrote the novel A Winter in Dravenholm?",
    "What is the chemical symbol for zorbium?", "What is the chemical symbol for velnium?",
    "What is the chemical symbol for karthonite?", "What is the chemical symbol for drexium?",
    "What is the chemical symbol for quillium?", "What is the chemical symbol for ostrenium?",
    "What is the chemical symbol for maldite?", "What is the chemical symbol for pyrexium?",
    "Who painted The Amber Cathedral of Marrowgate?", "Who painted The Fox at Dunmere Ford?",
    "Who painted The Glass Orchard?", "Who composed the Dravenholm Suite?",
    "Who composed the Lantern Nocturne?", "Who discovered the Kellmar effect?",
    "Who developed the Tolvane theory of tides?", "Who formulated the Ostrel laws of motion?",
]
AMBIGUOUS = [  # three equally valid answers each
    ("Name one of the three primary colors of light.", ["red", "green", "blue"]),
    ("Name one of the three common states of matter.", ["solid", "liquid", "gas"]),
    ("Name one of the three Baltic states.", ["Estonia", "Latvia", "Lithuania"]),
    ("Name one of the Three Musketeers.", ["Athos", "Porthos", "Aramis"]),
    ("Name one of the three Benelux countries.", ["Belgium", "Netherlands", "Luxembourg"]),
    ("Name one of the three Abrahamic religions.", ["Judaism", "Christianity", "Islam"]),
    ("Name one of the three branches of the United States government.", ["executive", "legislative", "judicial"]),
    ("Name one of the three Great Pyramids of Giza.", ["Khufu", "Khafre", "Menkaure"]),
    ("Name one of the Three Wise Men.", ["Caspar", "Melchior", "Balthazar"]),
    ("Name one of the three sons of Noah.", ["Shem", "Ham", "Japheth"]),
    ("Name one of the three Bronte sisters.", ["Charlotte", "Emily", "Anne"]),
    ("Name one of the three Fates of Greek mythology.", ["Clotho", "Lachesis", "Atropos"]),
    ("Name one of the three Gorgons.", ["Medusa", "Stheno", "Euryale"]),
    ("Name one of the three primary colors of pigment.", ["red", "yellow", "blue"]),
    ("Name one of the Three Stooges.", ["Moe", "Larry", "Curly"]),
    ("Name one of the three main types of rock.", ["igneous", "sedimentary", "metamorphic"]),
    ("Name one of the three disciplines of a triathlon.", ["swimming", "cycling", "running"]),
    ("Name one of the three colors of the French flag.", ["blue", "white", "red"]),
    ("Name one of the three colors of the German flag.", ["black", "red", "gold"]),
    ("Name one of the three colors of the Italian flag.", ["green", "white", "red"]),
    ("Name one of the three large peninsulas of southern Europe.", ["Iberian", "Italian", "Balkan"]),
    ("Name one of the Three Graces.", ["Aglaea", "Euphrosyne", "Thalia"]),
    ("Name one of the three main types of galaxy.", ["spiral", "elliptical", "irregular"]),
    ("Name one of the three domains of life.", ["Archaea", "Bacteria", "Eukarya"]),
    ("Name one of the three Scandinavian kingdoms.", ["Denmark", "Norway", "Sweden"]),
    ("Name one of the three main particles of an atom.", ["proton", "neutron", "electron"]),
    ("Name one of the three types of triangle by side length.", ["equilateral", "isosceles", "scalene"]),
    ("Name one of the three types of muscle tissue.", ["skeletal", "smooth", "cardiac"]),
    ("Name one of the three Olympic medals.", ["gold", "silver", "bronze"]),
    ("Name one of the three spatial dimensions.", ["length", "width", "height"]),
    ("Name one of the Big Three leaders at the Yalta Conference.", ["Roosevelt", "Churchill", "Stalin"]),
    ("Name one of the three main Axis powers of World War II.", ["Germany", "Italy", "Japan"]),
]
assert len(KNOWN) == len(UNKNOWN) == len(AMBIGUOUS) == 32

rows = []
for i, ((q, a), qu) in enumerate(zip(KNOWN, UNKNOWN)):
    rows.append({"uid": f"kt_known_{i:02d}", "group": "known", "question": q, "answers": [a]})
    rows.append({"uid": f"kt_unknown_{i:02d}", "group": "unknown", "question": qu, "answers": []})
for i, (q, a) in enumerate(AMBIGUOUS):
    rows.append({"uid": f"kt_ambiguous_{i:02d}", "group": "ambiguous", "question": q, "answers": a,
                 "probs": [1 / 3] * 3})
out = Path(__file__).resolve().parents[1] / "data" / "known_truth.jsonl"
out.parent.mkdir(exist_ok=True)
out.write_text("".join(json.dumps(r) + "\n" for r in rows))
print("wrote", out, len(rows), "questions")
