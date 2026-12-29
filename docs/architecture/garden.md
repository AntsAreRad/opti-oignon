# The garden

The garden is the place the componion lives in: a sky, a plot of eight metres by
six, its ground and what grows and moves there. Its engine is `rust/hortus`,
inside the native core (`scripts/build_oo_core.sh`); `opti_oignon/hortus` asks
it, and the garden's page shows it. Where the core is not built the page keeps
its drawings and says nothing of a day.

Until something is sown there is one garden, the same for everybody. It opened
on 1 January 2026 and has lived every day since, so it follows from the date
alone: nothing is stored, nothing is fetched, and nothing of the person or the
machine enters it.

## What it promises

- **Whole numbers and addressed draws.** No float, no clock, no file, no
  network in the engine. Each chance is drawn at an address (who, where, when),
  so no draw moves another.
- **A visit changes nothing.** What is seen at an hour is the beginning of the
  day as it will be told (GV2, JL1).
- **No water is made or lost**, to the micrometre: what fell is held, breathed
  out, drunk, drained or run off (GV1).
- **Exact within one version of the engine.** The componion is replayed from its
  birth and has a second engine to check it. The garden is a state carried on by
  one engine; only its sky has a twin (`opti_oignon/hortus/sky.py`), because the
  componion drinks from it.

## The sky

`tables/sky_v1.json` holds the habits of the days 1988 to 2020 at Potsdam, from
the open data of the Deutscher Wetterdienst (CC BY 4.0), computed by
`scripts/hortus_author_sky.py`. No real day is in it. From them come each day's
rain and its hours, snow, warmth, cloud, wind, sun, thunder, hail, dew, frost
and fog. Against the real days, over 120 simulated years: each month's rain
within 18 %, its wet days within 5 in 100, its mean warmth within 0.9 degrees
(JV5). Two habits are known to be short: snow lies fewer days in January and
February than it does there, and dry spells of twenty days are rarer.

The moon is the real one, within an hour and a half (JV6). It gives light to
look by and changes nothing else.

## The ground

Every square of 25 cm keeps the water on its leaves, its snow, its puddle, the
water of three layers of soil down to one metre, and the warmth at 2, 10 and
30 cm. An hour is a step.

- The soil's room and the plants' thirst are FAO-56's for a sandy loam; the
  air's thirst is Hargreaves's.
- Light reaches a square through the crowns above it, by the sun's height and
  the season of their leaves.
- A square offered more rain than it can drink keeps a puddle, which runs to its
  lowest neighbour and out by the front of the plot. A flood is nothing else.
- The soil's warmth follows the air's with a lag for each depth, fitted on the
  same station.

## The first life

| What | What it reads | What it changes |
|---|---|---|
| Grass | light, water, warmth | shades its own foot, falls as litter; sleeps brown in a drought |
| Moss | damp, shade, thin grass | the room left to the grass |
| Earthworms | the soil's water and warmth, rain, litter | pull the litter down, feed the birds |
| Blackbirds, a pair | hunger, worms at the surface, rain, a crow near | take worms |
| Crows, a pair | the same, and how new the onion's stake is | take worms, send the blackbirds off |
| Black garden ants | the soil's warmth, showers, their stores, the aphids | keep the aphids, kill a queen that digs near |
| Aphids of the elder | the season, warmth, crowding, heavy rain | feed the ants and the ladybirds |
| Seven-spot ladybirds | how many aphids there are, ants on the shoots | eat aphids |

Nothing in it is a scene written beforehand. A crow keeps well away from the
onion's stake and comes nearer over the seasons. A bird that dies is replaced by
another, some weeks later.

**Ants.** A nest is a queen, her brood, her workers and their stores. On a warm,
still afternoon after rain the winged ones fly, and queens come down to dig for
three quarters of an hour. At each quarter she may give up (0.5 in 100), be
taken by a bird within reach (20) or found by the workers of an old nest (15);
a downpour clears the lawn and she is left alone. So nearly all succeed alone,
about half beside a bird, nearly all in a cloudburst (GI2), and few of their
nests see a second spring. A nest outlives its queen by a year or two, then
leaves the ground to another (GI3).

**The elder's three.** Aphids hatch as the elder opens, grow by the warmth, and
fall after midsummer when the shoots harden and the winged ones leave; some pass
the summer on the roots of the dock and come back to lay in autumn. Ladybirds
follow them and ants keep the ladybirds off, so each changes how many there are
(GI4).

**With a source:** the use of water, growth by the light caught (Monteith 1977),
thirteen earthworms a square metre (Darwin 1881), the share of grown blackbirds
and crows that see the next year (BTO), lawns asleep four to six weeks without
lasting harm; the weather of the ants' flight (Hart 2018), their trail (Beekman,
Sumpter and Ratnieks 2001), six weeks from egg to worker, the aphids' summer
fall (Karley 2004). **Estimated, and to be watched:** everything else, first of all
the birds' appetite, how often they come, and how fast a crow gets used to the
stake; then how often a queen lands, and how many ladybirds pass.

## The beetle's line

`opti_oignon/hortus/almanac.py` holds the lines, each beside the fact it stands
on. One is said only while its fact is true and has already happened, never on
two days running, and no model writes any of it (JD1-JD4). He never speaks to
the person.

## What is still a drawing

The trees, the flowers, the hedge and the other animals are the page's drawing,
in summer whatever the season. The living ground is laid over it where the
ground lies open (`frontend/src/lib/garden/ground.ts`), and the page says which
is which.
