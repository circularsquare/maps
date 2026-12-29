# T-8263 plan

**Call made mid-build, 12-29 10:22 (orchestrator, answering t8263's question 1):** The former: new lines and loops already known to run one way get the new hint, everything else keeps today's words, touch stays as it is. No WASM change. Those are the players who asked. Question: "T-8263: service/build.rs sets oneWay only on closed bus loops. An existing open line can retain either direction for later closure, so !loop || oneWay could mislabel it. Should I show the new hint only for new lines and existing known one-way loops, leaving existing open lines generic, or expose the saved setting through WASM for every closure? I favor the former for the app-only hint scope. Touch has only Tap a point to loop there before a target is known, so I would keep that generic."

