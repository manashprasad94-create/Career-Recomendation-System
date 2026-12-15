const form = document.querySelector('form');
const pages = [...form.querySelectorAll('fieldset')];
const next = document.querySelector('#next');
const back = document.querySelector('.back');
let index = 0;
function show() {
  pages.forEach((page, i) => page.hidden = i !== index);
  document.querySelector('#stage').textContent = index < 6 ? 'Work interests' : 'Subject preferences';
  document.querySelector('#count').textContent = 'Question ' + (index + 1) + ' of ' + pages.length;
  document.querySelector('progress').value = form.querySelectorAll(':checked').length;
  next.disabled = !pages[index].querySelector(':checked');
  next.textContent = index === pages.length - 1 ? 'See results →' : 'Next →';
  back.disabled = index === 0;
}
form.onchange = show;
back.onclick = () => { index--; show(); };
next.onclick = () => {
  if (index === pages.length - 1) form.requestSubmit();
  else { index++; show(); pages[index].querySelector(':checked, input').focus(); }
};
show();
