use js_sys::{Map, Object, Reflect};
use qcore_director::{Disposition, Event, EventKind, Factor, Link, LootItem, LootTable, WorldSpec};
use wasm_bindgen::prelude::*;

use crate::error::Failure;
use crate::input;

/// The quantum director: enemy intents, worlds and loot from one run seed, with a log
/// that replays.
///
/// A key names a stream of decisions. It is not empty and holds no whitespace, `,` or `#`.
/// Call `free()` when done with it.
#[wasm_bindgen]
pub struct Director {
    inner: qcore_director::Director,
}

#[wasm_bindgen]
impl Director {
    /// `runSeed` is a `BigInt` from 0 to 2^64 - 1.
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(js_name = runSeed, unchecked_param_type = "bigint")] run_seed: JsValue,
    ) -> Result<Director, Failure> {
        let run_seed = input::seed(run_seed, "runSeed")?;
        Ok(Director {
            inner: qcore_director::Director::new(run_seed),
        })
    }

    #[wasm_bindgen(getter, js_name = runSeed)]
    pub fn run_seed(&self) -> u64 {
        self.inner.run_seed()
    }

    /// The seed of stream `key`, for the game's own generators such as a map's. Writes no
    /// log line and accepts any text.
    #[wasm_bindgen(js_name = streamSeed)]
    pub fn stream_seed(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
    ) -> Result<u64, Failure> {
        let key = input::text(&key, "key")?;
        Ok(qcore_director::stream_seed(self.inner.run_seed(), &key))
    }

    /// Sets the four base weights of `key`: Patrol, Chase, Flee, Ambush.
    #[wasm_bindgen(js_name = setDisposition)]
    pub fn set_disposition(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number[] | Float64Array")] weights: JsValue,
    ) -> Result<(), Failure> {
        let key = input::text(&key, "key")?;
        let weights = input::numbers(&weights, "weights")?;
        let weights: [f64; 4] = weights.try_into().map_err(|w: Vec<f64>| {
            Failure::argument(format!("weights must hold 4 numbers, got {}", w.len()))
        })?;
        Ok(self
            .inner
            .set_disposition(&key, Disposition::new(weights)?)?)
    }

    /// Sets how much noise blurs every later decision of `key`: 0 none, 1 a uniform draw.
    #[wasm_bindgen(js_name = setDecoherence)]
    pub fn set_decoherence(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] strength: JsValue,
    ) -> Result<(), Failure> {
        let key = input::text(&key, "key")?;
        let strength = input::number(&strength, "strength")?;
        Ok(self.inner.set_decoherence(&key, strength)?)
    }

    /// The decoherence of `key`, 0 when none was set.
    pub fn decoherence(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
    ) -> Result<f64, Failure> {
        Ok(self.inner.decoherence(&input::text(&key, "key")?))
    }

    /// Adds an event, with a magnitude from 0 to 4, that the next decision of `key` uses.
    #[wasm_bindgen(js_name = pushEvent)]
    pub fn push_event(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
        #[wasm_bindgen(unchecked_param_type = "EventKind")] kind: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] magnitude: JsValue,
    ) -> Result<(), Failure> {
        let key = input::text(&key, "key")?;
        let kind: EventKind = input::text(&kind, "kind")?.parse()?;
        let magnitude = input::number(&magnitude, "magnitude")?;
        Ok(self.inner.push_event(&key, Event::new(kind, magnitude)?)?)
    }

    /// The exact probabilities of Patrol, Chase, Flee and Ambush for the next decision of
    /// `key`, without deciding.
    #[wasm_bindgen(js_name = intentDistribution)]
    pub fn intent_distribution(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
    ) -> Result<Vec<f64>, Failure> {
        let key = input::text(&key, "key")?;
        Ok(self.inner.intent_distribution(&key)?.to_vec())
    }

    /// Decides the intent of `key` and uses up its events.
    #[wasm_bindgen(unchecked_return_type = "Intent")]
    pub fn decide(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
    ) -> Result<String, Failure> {
        let key = input::text(&key, "key")?;
        Ok(self.inner.decide(&key)?.as_str().to_owned())
    }

    /// Decides for 1 to 4 members together and uses up their events. Each member after the
    /// first copies the first one's intent with probability `strength`, 0 to 1.
    #[wasm_bindgen(js_name = decidePack, unchecked_return_type = "Intent[]")]
    pub fn decide_pack(
        &mut self,
        #[wasm_bindgen(js_name = packKey, unchecked_param_type = "string")] pack_key: JsValue,
        #[wasm_bindgen(js_name = memberKeys, unchecked_param_type = "string[]")]
        member_keys: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] strength: JsValue,
    ) -> Result<Vec<String>, Failure> {
        let pack_key = input::text(&pack_key, "packKey")?;
        let members = input::array(&member_keys, "memberKeys")?
            .iter()
            .map(|key| input::text(key, "member key"))
            .collect::<Result<Vec<_>, _>>()?;
        let members: Vec<&str> = members.iter().map(String::as_str).collect();
        let strength = input::number(&strength, "strength")?;
        let intents = self.inner.decide_pack(&pack_key, &members, strength)?;
        Ok(intents.iter().map(|i| i.as_str().to_owned()).collect())
    }

    /// Generates the world `key` from 1 to 16 factors, each on with probability `prior`
    /// before the links. A link turns factor `to` by `strength`, -1 to 1, when factor
    /// `from` is on; both are indices into `factors`. Returns the factors in order, by
    /// name.
    #[wasm_bindgen(js_name = generateWorld, unchecked_return_type = "Map<string, boolean>")]
    pub fn generate_world(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Factor[]")] factors: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Link[]")] links: JsValue,
    ) -> Result<Map, Failure> {
        let key = input::text(&key, "key")?;
        let factors = input::array(&factors, "factors")?
            .iter()
            .map(|f| {
                Ok(Factor {
                    name: input::text(&input::field(f, "factor", "name")?, "factor name")?,
                    prior: input::number(&input::field(f, "factor", "prior")?, "factor prior")?,
                })
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let links = if links.is_undefined() {
            Vec::new()
        } else {
            input::array(&links, "links")?
        };
        let links = links
            .iter()
            .map(|l| {
                let field = |name| input::field(l, "link", name);
                Ok(Link {
                    from: input::index(&field("from")?, "link from")?,
                    to: input::index(&field("to")?, "link to")?,
                    strength: input::number(&field("strength")?, "link strength")?,
                })
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let world = self
            .inner
            .generate_world(&key, &WorldSpec::new(factors, links)?)?;
        // A map, not an object: an object would lose a factor named "__proto__".
        let map = Map::new();
        for (name, &on) in world.names().iter().zip(world.values()) {
            map.set(&name.into(), &on.into());
        }
        Ok(map)
    }

    /// Rolls an item and returns its index. The table has 2, 4, 8 or 16 weights, from the
    /// most common item to the rarest. A positive `luck`, up to 1, favours the later
    /// items; a negative one, down to -1, the earlier.
    #[wasm_bindgen(js_name = rollLoot)]
    pub fn roll_loot(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] key: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number[] | Float64Array")] weights: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] luck: JsValue,
    ) -> Result<usize, Failure> {
        let key = input::text(&key, "key")?;
        let luck = input::number(&luck, "luck")?;
        // The names change neither the roll nor the log.
        let items = input::numbers(&weights, "weights")?
            .into_iter()
            .map(|weight| LootItem {
                name: String::new(),
                weight,
            })
            .collect();
        Ok(self.inner.roll_loot(&key, &LootTable::new(items)?, luck)?)
    }

    /// The replay log. Keep a copy outside the module: it is lost if the module traps.
    pub fn log(&self) -> String {
        self.inner.log()
    }

    /// Continues a director from its log, checking every result in it. Throws when the log is
    /// refused, as every log of another Q-Core version is.
    #[wasm_bindgen(js_name = fromLog)]
    pub fn from_log(
        #[wasm_bindgen(unchecked_param_type = "string")] text: JsValue,
    ) -> Result<Director, Failure> {
        let (inner, _) = qcore_director::Director::from_log(&input::text(&text, "text")?)?;
        Ok(Director { inner })
    }

    /// Replays a log and checks every result in it. Throws when the log is refused.
    #[wasm_bindgen(unchecked_return_type = "ReplayReport")]
    pub fn replay(
        #[wasm_bindgen(unchecked_param_type = "string")] text: JsValue,
    ) -> Result<Object, Failure> {
        let report = qcore_director::Director::replay(&input::text(&text, "text")?)?;
        let object = Object::new();
        for (name, value) in [("lines", report.lines), ("decisions", report.decisions)] {
            // Setting a property of a fresh object cannot fail.
            let _ = Reflect::set(&object, &name.into(), &(value as f64).into());
        }
        Ok(object)
    }
}
