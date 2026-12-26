# T-7872: the curve handle's diamond is easy to see in dark mode

Anita, 12-25, with a screenshot of Istanbul in dark mode (a Discord complaint): "the curve adjusting diamond is hard to see on dark
mode. it should be white in black. but its just a hollow black diamond."

- The diamond gets the same look as the square handles at the track's ends: a white inside with a black outline, in light and dark
  mode alike. It was hollow so as not to be taken for a square (T-2977); its shape and size keep it apart, so those stay.
- Use the square handle's own colors (one source for both), including its hover and dragged states. Only the pseudo-element changes,
  not the hit area. Correct the T-2977 comment, and the docs if they call it hollow.
- Check: typecheck, and one screenshot with both handles in dark mode and one in light mode, over a demand circle and beside it.
- Changelog, one item (fix): "easier to see curve handles in dark mode".

## Production files

- trainworld/app/src/ui/style-main.css, trainworld/changelog/next.json
