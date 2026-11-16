import { content } from "../content";
import "./interval.css";

/** The space where the lights go down: the one crossing from the paper half of the page to the ink half. It is
 *  about one window tall, so the light block above is off screen before the background passes the mid-tone and
 *  the dark block below comes in only after (see useDusk). Its one line flips colour at mid-dusk. */
export function Interval() {
  return (
    <div className="interval" aria-hidden="true">
      <p>{content.interval.line}</p>
    </div>
  );
}
